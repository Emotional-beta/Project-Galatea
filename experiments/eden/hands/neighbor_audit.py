"""Independent checks of 004-D clocks, sensory evidence, memory and frozen forecasts."""
from neighbor_life import (BEGIN,CUT,END,NATURAL,LAYOUTS,OUT,B,ROOT,COMMON,DAY,Days,restore,
                           verify_files,LagTape,token,readnp,np,eq,read,csvout,run_jobs,target,JOBS)
from neighbors import CODE,LOCK,FROZEN,FINAL,snapshot,check_snapshot
from neighbor_eye import TASKS,unpack,roster,BLEND,cues,digest
from neighbor_score import SCORED,MODELS,TRAIN_MIN,TEST_MIN
from elders_neighbors import FILES,FOLDER
from elder import read_world


def check_sensor(v,z,peer,marks,initial,kind):
    """Reconstruct observation and question masks from body traces, not the learner."""
    t = np.arange(v["mark"].shape[1])
    pos = z["pos"]
    who = peer[v["slot"],np.arange(len(pos))[:,None]]
    eq(who[who,t],np.broadcast_to(np.arange(len(pos))[:,None],pos.shape))
    act = z["trace"][...,5].astype(int)
    actor = pos[who,t]
    look = (act != 13) & (abs(pos//5-2) <= 1) & (abs(actor//5-2) <= 1)
    eq(v["mark"],np.where(look,marks[who],-1))
    eq(v["actor"],np.where(look,actor,-1))
    eq(v["scene"],np.broadcast_to(t//36%4,pos.shape))
    same = np.zeros_like(look)
    same[:,:-1] = look[:,:-1] & look[:,1:] & (who[:,:-1]==who[:,1:])
    same[:,DAY-1::DAY] = False
    eq(v["both"],same)
    meal = np.where(np.isin(act,[11,12]) & ~z["eat"],act-11,-1)
    eq(v["fruit"],np.where(look,meal[who,t],-1))
    eq(v["move"],np.where(same & (actor//5==2),z["trace"][who,t,0]!=actor,-1))
    before = np.concatenate((initial.stock[:,None],z["trace"][:,:-1,8:10]),axis=1)
    before = np.minimum(before + (t%24==0)[None,:,None],3)
    free = before - (z["full"][...,None] & (kind[:,None,None]==[0,1]))
    tree = z["trace"][...,10:12].astype(int)
    d = abs(pos[...,None]%5-tree%5)+abs(pos[...,None]//5-tree//5)
    can = ((free>0) & (d>=2)).all(2)
    eq(v["eligible"],look & can[who,t])
    ans = np.full(pos.shape,-1)
    i,j = np.nonzero(same & can[who,t])
    ans[i,j] = meal[who[i,j],j+1]
    eq(v["fruit_test"],ans)
    for key in TASKS:
        eq(v[key+"_live"]>=0,look)
        assert (v[key+"_recall"]<t+int(z["begin"])).all()


def query(s,i,m,h):
    """Read blend independently from a row of saved pages and weights."""
    pages = s["pages"][i]
    hit = (pages["mark"]==m[:,None]) & (pages["tick"]>=0)
    freq = (1+(hit & (pages["y"]==1)).sum(1))/(2+hit.sum(1))
    w = s["weights"]
    net = 1/(1+np.exp(-w[i,0]-w[i,1+m]-w[i,17+h]))
    return (.5*(freq+net)).astype("f4")


def check_memory(v,social,prev,begin):
    ids = np.arange(len(v["slot"]))
    for task in TASKS:
        s = unpack(social,task)
        prior = unpack(prev,task) if prev is not None else cues.empty(len(ids))
        y = v[task]
        i,j = np.nonzero(y>=0)
        counts = prior["counts"].copy()
        np.add.at(counts,(i,v["mark"][i,j],y[i,j]),1)
        eq(s["counts"],counts)
        eq(s["head"],counts.sum((1,2))%cues.LIMIT)
        pages = s["pages"]
        eq((pages["tick"]>=0).sum(1),np.minimum(cues.LIMIT,counts.sum((1,2))))
        i,j = np.nonzero(pages["tick"]>=begin)
        offset = pages["tick"][i,j]-begin
        eq(pages["y"][i,j],y[i,offset])
        eq(pages["mark"][i,j],v["mark"][i,offset])
        eq(pages["scene"][i,j],v["scene"][i,offset])
        # First sighting in this period has not yet prompted an update of this memory.
        see = v["mark"]>=0
        i = ids[see.any(1)]
        j = see[i].argmax(1)
        p = query(prior,i,v["mark"][i,j],v["scene"][i,j])
        np.testing.assert_allclose(p,v[task+"_live"][i,j],atol=1e-7,rtol=0)


def check_questions(qa,layout,source,v):
    for task in TASKS:
        a = qa[task+"_"+layout]
        label = v["fruit_test" if task=="fruit" else "move"]
        i,j = np.nonzero(label>=0)
        eq(a["id"],i)
        eq(a["tick"],CUT+j)
        eq(a["y"],label[i,j])
        eq(a["mark"],v["mark"][i,j])
        eq(a["start"],v["actor"][i,j])
        eq(a["finish"],v["actor"][i,j+1])
        if task=="move":
            eq(a["y"],a["start"]!=a["finish"])
        else:
            trees = dict(old=[5,19],mirror_x=[9,15],mirror_y=[15,9])
            eq(a["finish"],np.array(trees[layout])[a["y"]])
        s = unpack(source,task)
        # Read unique observer/texture/time queries, ignoring test outcomes and counts.
        queries,inv = np.unique(np.stack((i,a["mark"],a["scene"]),axis=1),
                                axis=0,return_inverse=True)
        actual = query(s,*queries.T)
        np.testing.assert_allclose(actual[inv],a["p"][:,-1,0],atol=1e-7,rtol=0)
        eq(a["p"][:,-1,2],.5*(a["p"][:,-1,0]+a["p"][:,-1,1]))
        same = source["marks"][source["pairs"][0,i]]==source["marks"][source["pairs"][1,i]]
        for col in (1,2,3):
            eq(a["p"][same,: ,0],a["p"][same,:,col])


def audit_job(job):
    name = token(*job)
    qa = readnp(OUT/"questions"/name)
    eq(qa["models"],MODELS)
    rows = []
    _,pairs,phase,marks = roster(job[0])
    for stage,manifest in (("learn","learning.csv"),("test","archives.csv")):
        learning = stage=="learn"
        start,end = (BEGIN,CUT) if learning else (CUT,END)
        records = [r for r in read(OUT/manifest) if r["file"]==name]
        assert len(records)==(3 if learning else 5)
        reference = None
        for r in records:
            c,src = r["condition"],r["source"]
            earlier = B/"natural"/"children"/src if learning else target(src,"learn")
            dest = target(c,stage)
            verify_files(dest,name,r)
            for k in ("view","social"):
                assert digest(dest/k/name)==r[k+"_hash"]
            assert digest(earlier/"tool"/name)==r["previous_tool"]
            assert digest(COMMON/src/name)==r["sight_hash"] and digest(CODE)==r["code"]
            assert int(r["tick"])==end
            p,initial = (Days.load(f/"body"/name) for f in (dest,earlier))
            old = readnp(earlier/"tool"/name)
            tool = readnp(dest/"tool"/name)
            assert tool["body_hash"]==r["body_hash"] and tool["observation_hash"]==r["sight_hash"]
            assert p.alive.all() and tool["tick"]==p.tick+94320==end
            eq(p.y.at,10982400+600*(end-BEGIN))
            eq(p.y.at,initial.y.at+600*(end-start))
            eq(p.ids,initial.ids)
            eq(p.first,initial.first)
            for field in ("kind","rule","site"):
                eq(tool[field],old[field])
            trees = {"mirror_x":[9,15],"mirror_y":[15,9]}.get(c,[5,19])
            eq(p.tree,np.broadcast_to(trees,p.tree.shape))
            restore(p,tool,readnp(COMMON/src/name),src)
            LagTape(p,tool,end,end)
            z = readnp(dest/"raw"/name)
            assert z["begin"]==start and z["pos"].shape==(128,end-start)
            eq(z["pos"][:,0],initial.y.pos)
            eq(z["trace"][:,:2,12],initial.calories)
            eq(z["full"][:,0],old["loaded"])
            eq(z["trace"][:,-1,0],p.y.pos)
            eq(z["trace"][:,-1,8:10],p.stock)
            eq(z["trace"][...,10:12],np.broadcast_to(trees,z["trace"][...,10:12].shape))
            if reference is None:
                reference = z["draw"].copy()
            eq(reference,z["draw"])
            s = readnp(dest/"social"/name)
            v = readnp(dest/"view"/name)
            assert int(s["tick"])==end and int(v["begin"])==start
            eq(s["ids"],p.ids)
            eq(s["pairs"],pairs)
            eq(s["phase"],phase)
            eq(s["marks"],marks)
            prev = None
            if not learning:
                assert r["previous_social"]==digest(earlier/"social"/name)
                prev = readnp(earlier/"social"/name)
            else:
                assert r["forecast_hash"]==digest(dest/"forecast"/name)
            phase_day = np.arange(end-start)//DAY
            flip = np.array([0,1,1,0])[phase_day%4]
            eq(v["slot"],(phase[:,None]+flip[None,:]+int(not learning))%2)
            check_sensor(v,z,pairs,marks,initial,tool["kind"])
            check_memory(v,s,prev,start)
            if not learning and src=="linked":
                check_questions(qa,"old" if c=="linked" else c,prev,v)
            rows.append(dict(file=name,condition=c,period=stage,n=len(p.ids),tick=end,
                             age=int(p.y.at[0]),visible=int((v["mark"]>=0).sum()),
                             seen_meals=int((v["fruit"]>=0).sum()),
                             fruit=int((v["fruit_test"]>=0).sum()),move=int((v["move"]>=0).sum()),
                             minimum=float(z["trace"][...,6].min())))
    return rows


def check_primary():
    people = {tuple(r[k] for k in ("task","seed","arm","id")):r for r in read(OUT/"people.csv")
              if r["variant"]=="main" and r["layout"]=="both"}
    assigned = read(OUT/"coverage.csv")
    assert len(assigned)==2304
    for r in assigned:
        key = tuple(r[k] for k in ("task","seed","arm","id"))
        ok = min(int(r["train"+k]) for k in "01")>=TRAIN_MIN[r["task"]]
        ok &= min(int(r[lay+"_test"+k]) for k in "01" for lay in LAYOUTS)>=TEST_MIN[r["task"]]
        assert ok==(r["qualified"]=="1") and ok==(key in people)
        if ok:
            for k in "01":
                assert sum(int(r[lay+"_test"+k]) for lay in LAYOUTS)==int(people[key]["n"+k])
    return len(people)


def audit():
    for f in (LOCK,CODE,FROZEN,FINAL,SCORED):
        check_snapshot(f)
    elders = read(OUT/"elders.csv")
    assert len(elders)==42 and sum(int(r["n"]) for r in elders)==5091
    for r in elders:
        assert int(r["tick"])==END and r["design"]==digest(LOCK)
        for k in FILES:
            assert digest(FOLDER/k/r["file"])==r[k]
        assert read_world(int(r["seed"]),r["arm"],FOLDER)[0].tick==END
    checks = [r for batch in run_jobs(audit_job,JOBS,5) for r in batch]
    assert len(checks)==72
    n = check_primary()
    csvout(OUT/"audit.csv",checks)
    snapshot(OUT/"end.sha256",[LOCK,CODE,FROZEN,FINAL,SCORED,ROOT/"neighbor_audit.py",
                                OUT/"learning.csv",OUT/"archives.csv",OUT/"elders.csv",OUT/"audit.csv"])
    check_snapshot(OUT/"end.sha256")
    print("children",len(checks),"elders",len(elders),"world",END,"qualified tasks",n)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    audit()
