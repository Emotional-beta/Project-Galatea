"""Verify both generations at all four boundaries and replay with the recorded clocks."""
from visit_base import *
from visit_baseline import check_files
from visit_world import verify_files,read_world,view_key
from visit_kernel import WIDTH
from visit_record import scenes
from neighbor_life import COMMON, Days, restore, LagTape
from neighbor_eye import unpack,timetable,roster as peer_roster
from sensation import bodily_cost,H
from functools import lru_cache


def check_senior(row):
    verify_files(row)
    arm,name = row["arm"],row["file"]
    b,seed = int(row["block"]),int(row["seed"])
    end = BEGIN+(b+1)*SPAN
    dest = seniors(b)
    p,_,eyes,_,_,room,_,dev = read_world(seed,arm,dest)
    assert int(row["tick"])==p.tick==end and p.alive.all()
    earlier = ELDERS if not b else seniors(b-1)
    assert digest(earlier/"body"/name)==row["previous_body"]
    start = read_world(seed,arm,earlier)
    eq(eyes["mate"],start[2]["mate"])
    eq(eyes["marks"],start[2]["marks"])
    eq(p.ids,start[0].ids)
    eq(p.y.at,start[0].y.at+SPAN*600)
    with np.load(dest/"raw"/"main"/name) as z:
        assert int(z["begin"])==end-SPAN
        eq(z["pos"][:,0],start[0].y.pos)
        eq(z["final_pos"],p.y.pos)
        h = z["h0"]
        eq(h,start[2]["h"])
        key = view_key(z["view"])
        steps = z["raw_dir"]>=0
        act = z["act"]
        if int(row["visitors"]):
            with np.load(visitor_file(seed,arm,b)) as v:
                host = np.array([int(np.flatnonzero(p.ids==i)[0]) for i in v["ids"]])
                eq(v["live_old"],key[host])
                eq(v["live_pos"],z["pos"][host])
                eq(v["live_raw_dir"],z["raw_dir"][host])
                eq(v["live_h0"],h[host])
                eq(v["live_h"],eyes["h"][host])
                eq(v["live_sky"][:,OPEN:],9)
                eq(v["fixed_sky"][:,OPEN:],9)
                assert not ((v["live_old"]<9)&(v["live_gaze"]<9)).any()
                key[host] = np.where(v["live_gaze"]<9,v["live_gaze"],key[host])
        i,j = np.nonzero(steps & (key<9))
        np.add.at(h,(i,key[i,j],act[i,j]),1)
        eq(eyes["h"],h)
    with np.load(dest/"trial"/name) as trial:
        eq(trial["loaded"][:,0],start[-1]["basket"])
        eq(trial["rule"],dev["rule"])
        eq(trial["kind"],dev["kind"])
        assert (trial["energy"]>0).all()
    return dict(file=name,category="elders",block=b,n=len(p.ids),tick=end,visible=int((key<9).sum()),
                updated=len(i),minimum=float(row["lowest"]))


def check_scores(p,b,c,z,ids):
    # Use the original 004-B function on the actual traces. Independently exclude
    # a successful pair straddling closure by requiring both touches inside.
    rows = {int(x["id"]):x for x in read(OUT/"people.csv")
            if (int(x["seed"]),x["arm"],int(x["block"]))==(p.seed,p.arm,b)}
    assert sorted(rows)==ids.tolist()
    time = (p.tick-SPAN+np.arange(0,SPAN,H))[:,None]
    curve = z["trace"][ids,:,6:8].astype(float)
    curve[...,1] /= 100
    cost = bodily_cost(curve.reshape(len(ids),-1,H,2),time).sum(1)/SPAN
    tag = ("live" if c=="linked" else c)+"_"
    np.testing.assert_allclose(cost,[float(rows[i][tag+"all_cost"]) for i in ids],rtol=1.e-12)
    for i in ids:
        op = z["op"][i,OPEN:]
        phase = z["phase"][i,OPEN:]
        drops = z["drop"][i,OPEN:]
        first = np.flatnonzero((phase==0)&(op>=0))
        expected = dict(offer=(phase>=0).any(),tried=len(first)>0,
                        pair=len(first)>0 and first[0]+1<CLOSE and op[first[0]+1]>=0,
                        success=len(first)>0 and first[0]+1<CLOSE and drops[first[0]+1],
                        repeated=drops[1:].sum()>=2,completed=drops[1:].sum())
        for k,value in expected.items():
            assert int(rows[i][tag+"after_"+k])==int(value),(i,b,c,k)


def check_kid(row):
    check_files(row)
    b,c,src,name = int(row["block"]),row["condition"],row["source"],row["file"]
    f = folder(c,b)
    old = folder(c,b-1) if b else OLD/"natural"/"children"/src
    end = BEGIN+(b+1)*SPAN
    assert row["code"]==digest(CODE if c in ("linked","replay") else PLAN)
    assert row["previous_tool"]==digest(old/"tool"/name)
    assert row["previous_social"]==digest(old/"social"/name)
    p = Days.load(f/"body"/name)
    initial = Days.load(old/"body"/name)
    t = readnp(f/"tool"/name)
    u = readnp(old/"tool"/name)
    assert int(row["tick"])==t["tick"]==p.tick+94320==end and p.alive.all()
    eq(p.y.at,initial.y.at+SPAN*600)
    eq(p.y.at,14438400+(end-BEGIN)*600)
    eq(p.ids,np.arange(128))
    eq(p.first,initial.first)
    eq(p.tree,initial.tree)
    assert t["body_hash"]==row["body_hash"]
    assert t["observation_hash"]==digest(COMMON/src/name)==row["sight_hash"]
    restore(p,t,readnp(COMMON/src/name),src)
    LagTape(p,t,end,end)
    z = readnp(f/"raw"/name)
    assert int(z["begin"])==end-SPAN
    eq(z["pos"][:,0],initial.y.pos)
    eq(z["full"][:,0],u["loaded"])
    eq(z["trace"][:,:2,12],initial.calories)
    eq(z["trace"][:,-1,0],p.y.pos)
    eq(z["trace"][:,-1,8:10],p.stock)
    eq(t["loaded"],((z["full"] & ~z["eat"]) | z["drop"])[:,-1])
    for k in ("kind","rule","site"):
        eq(t[k],u[k])
    win = readnp(f/"window"/name)
    eq(win["h0"],readnp(old/"window"/name)["h"] if b else 0)
    assert int(win["begin"])==end-SPAN
    eq(win["key"][:,OPEN:],9)
    use = np.zeros(128,bool)
    if c in ("linked","replay","blind"):
        for rec in roster():
            if (rec["seed"],rec["arm"],rec["block"])==(p.seed,p.arm,b):
                use[rec["id"]] = True
        assert use.sum()==32
        check_scores(p,b,c,z,np.flatnonzero(use))
        if c=="blind":
            use[:] = False
    eq(win["key"][~use],9)
    h = win["h0"].copy()
    i,j = np.nonzero((win["key"]<9)&(WIDTH[win["mask"]]>=2))
    np.add.at(h,(i,win["key"][i,j],z["trace"][i,j,5].astype(int)),1)
    eq(win["h"],h)
    old_social = readnp(old/"social"/name)
    social = readnp(f/"social"/name)
    view = readnp(f/"view"/name)
    _,pairs,phase,marks = peer_roster(p.seed)
    assert int(social["tick"])==end and int(old_social["tick"])==end-SPAN
    eq(social["pairs"],pairs)
    eq(social["marks"],marks)
    eq(view["slot"],timetable(phase,SPAN,True))
    for task in ("fruit","move"):
        state = unpack(social,task)
        before = unpack(old_social,task)["counts"].copy()
        r,jj = np.nonzero(view[task]>=0)
        np.add.at(before,(r,view["mark"][r,jj],view[task][r,jj]),1)
        eq(state["counts"],before)
        assert (state["pages"]["tick"]<end).all()
        assert (view[task+"_recall"]<np.arange(end-SPAN,end)).all()
    assert not view["both"][:,DAY-1::DAY].any()
    return dict(file=name,category=c,block=b,n=len(p.ids),tick=end,
                visible=int((win["key"]<9).sum()),updated=len(i),minimum=float(row["minimum"]))


def question_counts(rows):
    allrows = {(r["seed"],r["arm"],r["id"]):r for r in rows}
    assert len(allrows)==len(rows)==1152
    checked = []
    for seed,arm in JOBS:
        for b in range(BLOCKS):
            with np.load(period(b)/"probes"/token(seed,arm)) as probes:
                assert probes["begin"]==BEGIN+b*SPAN
                i = probes["front_row"]
                eq(probes["front_replay_child"],probes["front_child0"])
                eq(probes["front_replay_elder"],probes["front_elder0"])
                strict = probes["front_strict"]
                assert (probes["front_tv_elder"][strict]>0).all()
                assert (probes["front_tv_child"][strict]>0).all()
                eq(probes["front_returned"][strict],True)
                eq(probes["front_changed"][strict],True)
                assert (probes["front_elder0"][strict]!=probes["front_elder1"][strict]).all()
                for k,ident in enumerate(probes["ids"]):
                    r = allrows[str(seed),arm,str(ident)]
                    assert int(r["block"])==b
                    assert int(r["eligible"])==(i==k).sum()
                    assert int(r["strict"])==strict[i==k].sum()
                    checked.append((seed,arm,ident))
    assert len(set(checked))==1152


@lru_cache(maxsize=6)
def free_turns(name,b,c):
    with np.load(folder(c,b)/"raw"/name) as z:
        return z["trace"][...,5]<=10


def compare_tails(name,b,c,ids,actual,other):
    """Feeling.choose writes pending entries for the batch only when someone plays.

    A retained trajectory extends H steps beyond the actual sequence. Its energy
    and pressure matter throughout. Pending values are read only at sequence
    starts or action depths strictly below the recorded size.
    """
    x,y = actual["sensory"][ids],other["sensory"][ids]
    size = np.column_stack((actual["own"]["size"],actual["opened"]["size"]))
    missing = np.isnan(x)!=np.isnan(y)
    eq(x[~missing],y[~missing])
    people = set()
    for i,page,depth,k in zip(*np.nonzero(missing)):
        ident = ids[i]
        assert k>=2 and depth>=size[ident,page]
        start = int(actual["sensory_start"][ident,page])
        seg,j = divmod(start+int(depth)-BEGIN,SPAN)
        assert 0<=seg<b
        for z,condition in ((x,"linked"),(y,c)):
            play = free_turns(name,seg,condition)[:,j]
            assert not play[ident] and np.isfinite(z[i,page,depth,k])==play.any()
        people.add(ident)
    return len(people),int(missing.sum())


def check_starts(job):
    """Compare every input that can drive a child's actions, before the visit.

    Earlier visitors are peers of those still waiting. Their positions can
    already differ across archives. Count these passive memories separately.
    """
    seed,arm = job
    name = token(*job)
    result = []
    for b in range(BLOCKS):
        ids = [r["id"] for r in roster() if (r["seed"],r["arm"],r["block"])==(seed,arm,b)]
        assert len(ids)==32
        changes = {}
        for c in ("blind","replay"):
            different = np.zeros(len(ids),bool)
            tail,fields = 0,0
            if b:
                left,right = (folder(x,b-1) for x in ("linked",c))
                for part in ("body","tool","window","social"):
                    if part=="window":
                        with np.load(left/part/name) as a, np.load(right/part/name) as other:
                            eq(a["h"][ids],0)
                            eq(other["h"][ids],0)
                        continue
                    actual = readnp(left/part/name)
                    control = readnp(right/part/name)
                    assert actual.keys()==control.keys()
                    for k,v in actual.items():
                        w = control[k]
                        assert v.shape==w.shape and v.dtype==w.dtype
                        if k=="body_hash":
                            # Whole-batch hashes cover previously exposed peers too.
                            continue
                        if k=="sensory":
                            tail,fields = compare_tails(name,b,c,ids,actual,control)
                            continue
                        if not v.ndim or k=="pairs":
                            eq(v,w)
                            continue
                        assert len(v)==128
                        if part=="social":
                            different |= [v[i].tobytes()!=w[i].tobytes() for i in ids]
                        else:
                            assert v[ids].tobytes()==w[ids].tobytes(),(name,b,c,part,k)
            changes["peer_diff_"+c] = int(different.sum())
            changes["tail_people_"+c] = tail
            changes["tail_fields_"+c] = fields
        result.append(dict(seed=seed,arm=arm,block=b,visits=len(ids),matched=len(ids),**changes))
    return result


def verify(workers=5):
    for lock in (PLAN,CODE,BASELINE,ADULT,RECORDED,SCORED):
        check_snapshot(lock)
    ar = read(OUT/"elder_periods.csv")
    kr = read(OUT/"child_periods.csv")
    assert len(ar)==168 and len(kr)==180
    notes = run_jobs(check_senior,ar,workers)+run_jobs(check_kid,kr,workers)
    for b in range(BLOCKS):
        elders = [r for r in notes if r["block"]==b and r["category"]=="elders"]
        assert sum(r["n"] for r in elders)==5091
        for c in CONDITIONS:
            children = [r for r in notes if r["block"]==b and r["category"]==c]
            assert sum(r["n"] for r in children)==1152
    assert all(int(r["tick"])==END for r in read(OUT/"elders.csv")+read(OUT/"archives.csv"))
    question_counts(read(OUT/"people.csv"))
    matches = [r for subset in run_jobs(check_starts,JOBS,workers) for r in subset]
    assert sum(r["matched"] for r in matches)==1152
    csvout(OUT/"starts.csv",matches)
    csvout(OUT/"audit.csv",notes)
    snapshot(OUT/"end.sha256",[PLAN,CODE,BASELINE,ADULT,RECORDED,SCORED,
          ROOT/"visit_audit.py",OUT/"audit.csv",OUT/"archives.csv",OUT/"elders.csv",OUT/"starts.csv",
          OUT/"elder_periods.csv",OUT/"child_periods.csv",OUT/"people.csv",OUT/"gates.csv"])
    check_snapshot(OUT/"end.sha256")
    print("Verified",len(ar),len(kr),"world",END)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
