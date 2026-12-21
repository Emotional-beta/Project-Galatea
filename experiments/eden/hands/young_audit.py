"""Check the test archives and extract paired examples without advancing either generation."""
from young import OUT, BIRTH, NAT, OBS, BRANCH, CODE, LOCK, Y, T1,T2,T3, DAY, read, token, np
from young import check_snapshot, digest, readnp, Days, eq, csvout, recall
from sight import UNSEEN, W
from device import empty
from late_scenes import clock


def breakout(rows):
    data = {}
    for r in rows:
        if r["location"]=="moved":
            data.setdefault((r["seed"],r["arm"],r["id"]),{})[r["condition"]] = r
    for s in ("clear","slant","partial","all"):
        cases=[]
        for f in data.values():
            x = f["full"]
            which = "clear" if int(x["opportunity"]) else "slant" if int(x["complete_count"]) else "partial"
            if s in (which,"all"):
                cases.append(f)
        for c in Y["groups"]:
            sub = [d[c] for d in cases]
            metric = {k:sum(int(r[k]) for r in sub) for k in
                      ("left","near","offer","tried","correct","success","ever","ate")}
            yield dict(view=s,condition=c,n=len(cases),**metric,
                       turn_correct_if_touch=np.mean([float(r["first_conditional"]) for r in sub
                                                     if r["first_conditional"]]),
                       full_gain=sum(int(d["full"]["success"])>int(d[c]["success"]) for d in cases),
                       full_loss=sum(int(d["full"]["success"])<int(d[c]["success"]) for d in cases),
                       first_prob_changed=sum(d["full"]["first_prob"]!=d[c]["first_prob"] for d in cases))


def verify(seed,arm):
    name = token(seed,arm)
    p = Days.load(NAT/"morning"/name)
    assert p.tick+Y["days_start"]==T2
    old = readnp(NAT/"trace"/name)
    eq(old["watch"][:,-1,0],p.y.pos)
    with np.load(BIRTH/("K1-"+name)) as source:
        eq(source["ids"],p.ids)
    for c in Y["groups"]:
        path = OBS/c/name
        viewed = readnp(path)
        pages = viewed["pages"]
        if c!="full":
            assert (pages["contact"]==UNSEEN).all()
        if c in ("solo","fruit"):
            for k in ("wheel_x","travel_left","travel_right"):
                assert (pages[k]==UNSEEN).all()
        if c=="solo":
            assert (pages["after"]==UNSEEN).all()
        assert (pages["tick"]<T2).all()
        for loc in Y["locations"]:
            folder = BRANCH/loc/c
            body = folder/"body"/name
            q = Days.load(body)
            device = readnp(folder/"tool"/name)
            raw = readnp(folder/"raw"/name)
            eq(q.ids,p.ids)
            eq(device["ids"],p.ids)
            eq(raw["ids"],p.ids)
            eq(device["tick"],T3)
            assert q.tick==device["local_tick"]==T3-Y["days_start"]
            assert device["body_hash"]==digest(body) and device["observation_hash"]==digest(path)
            assert q.alive.all() and q.y.at.min()==96000+q.tick*600
            eq(q.y.at,p.y.at+DAY*600)
            eq(raw["pos"][:,0],p.y.pos)
            eq(raw["trace"][:,-1,0],q.y.pos)
            eq(raw["trace"][:,-1,6],q.y.energy)
            eq(raw["other"],recall(pages)[0])
            # Independently reconstruct every retained own record from physical actions.
            own = empty(len(p.ids))
            head = np.zeros(len(p.ids),int)
            i,j = np.nonzero((raw["phase"]==1)&(raw["op"]>=0))
            for a,b in zip(i,j):
                own[a,head[a]]=(p.tick+b,raw["op"][a,b-1],raw["op"][a,b],
                                device["kind"][a] if raw["drop"][a,b] else -1)
                head[a]=(head[a]+1)%own.shape[1]
            eq(device["pages"],own)
            eq(device["head"],head)
            yield dict(seed=seed,arm=arm,location=loc,condition=c,file=name,
                       n=len(p.ids),tick=T3,age_s=q.y.at[0],minimum=raw["trace"][...,6].min(),
                       at_end_min=q.y.energy.min(),at_end_max=q.y.energy.max(),
                       waiting=int((device["last"]>=0).sum()),loaded=device["loaded"].sum(),
                       body_hash=digest(body),sight_hash=digest(path),tool_hash=digest(folder/"tool"/name),
                       raw_hash=digest(folder/"raw"/name))


def examples():
    # Chosen after inspection for an angle contrast and a counterexample.
    for i,arm in ((34,"stable"),(34,"change"),(87,"change")):
        name = token(46501,arm)
        trace = readnp(NAT/"trace"/name)
        for c in Y["groups"]:
            pages = readnp(OBS/c/name)["pages"][i]
            raw = readnp(BRANCH/"moved"/c/"raw"/name)
            start = np.flatnonzero(raw["op"][i]>=0)[0]
            for t in range(W):
                row = pages[t]
                yield dict(file=name,id=i,condition=c,time=clock(T1+t),tick=T1+t,
                           pos=trace["pos"][i,t],**{k:row[k] for k in pages.dtype.names if k!="tick"},
                           old_action=trace["watch"][i,t,5],op="",p_turn="",p_pull="",u="",drop="",eat="")
            for t in range(min(DAY,start+4)):
                yield dict(file=name,id=i,condition=c,time=clock(T2+t),tick=T2+t,
                           pos=raw["pos"][i,t],old_action=raw["trace"][i,t,5],
                           op=raw["op"][i,t],p_turn=raw["prob"][i,t,0],p_pull=raw["prob"][i,t,1],
                           u=raw["draw"][i,t],drop=raw["drop"][i,t],eat=raw["eat"][i,t])


if __name__=="__main__":
    check_snapshot(LOCK)
    check_snapshot(CODE)
    signatures=set()
    for seed in Y["seeds"]:
        with np.load(BIRTH/f"child-{seed}.npz") as z:
            signatures.update(a.tobytes() for a in z["initial_m"])
    assert len(signatures)==384
    a = [r for s in Y["seeds"] for arm in Y["arms"] for r in verify(s,arm)]
    assert len(a)==72
    csvout(OUT/"archives.csv",a)
    csvout(OUT/"angle.csv",breakout(read(OUT/"people.csv")))
    csvout(OUT/"examples.csv",list(examples()))
    print("Verified",len(a),"branches from",len(signatures),"births")
