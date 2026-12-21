"""Read-only verification of the saved branch point, timing and end-of-day archives."""
from routes import *
from routefork import W,KEYS
from collections import Counter


def audit():
    check_snapshot(LOCK)
    check_snapshot(CODE)
    elders = read(OUT/"elders.csv")
    assert len(elders)==42 and sum(int(r["n"]) for r in elders)==5091
    assert all(int(r["tick"])==END and r["design"]==digest(LOCK) for r in elders)
    rows = read(OUT/"archives.csv")
    assert len(rows)==27 and len(set((r["file"],r["condition"]) for r in rows))==27
    counts = Counter()
    for r in rows:
        name,c = r["file"],r["condition"]
        folder = target(c)
        for k in ("body","tool","raw","predict"):
            assert digest(folder/k/name)==r[k+"_hash"]
        assert r["code"]==digest(CODE)
        t = readnp(folder/"tool"/name)
        p = Days.load(folder/"body"/name)
        ef = COMMON/c/name
        assert t["observation_hash"]==r["sight_hash"]==digest(ef)
        assert t["body_hash"]==r["body_hash"] and p.tick==16128 and t["tick"]==END and p.alive.all()
        eq(p.y.at,9772800)
        restore(p,t,readnp(ef),c)
        LagTape(p,t,END,END)
        if c!="linked":
            continue
        assert digest(OUT/"paired"/name)==r["paired"]
        x = readnp(OUT/"paired"/name)
        z = readnp(folder/"raw"/name)
        i,j = x["id"],x["tick"]-BEGIN
        assert len(j)==int(r["cases"]) and (j%24<=12).all()
        assert len(set(zip(i,j)))==len(j)
        eq(x["age"],7958400+j*600)
        old = Days.load(B/"natural/children/linked/body"/name)
        eq(x["energy"],np.where(j==0,old.y.energy[i],z["trace"][i,j-1,6]))
        for k in KEYS:
            eq(z[k][i[:,None],j[:,None]+np.arange(W)],x["main_"+k])
        # If the actions coincide throughout the resampling period, replay must agree thereafter.
        same = (x["main_op"][:,:4]==x["alt_op"][:,:4]).all(1)
        for k in KEYS:
            if k!="draw":
                eq(x["main_"+k][same],x["alt_"+k][same])
        counts["identical"]+=same.sum()
        counts["forks"]+=len(i)
        for key in ("unfinished","loaded","open_memory"):
            counts[key]+=int(r[key])
        for label in ("main","alt"):
            trace = x[label+"_trace"]
            meals = trace[:,:,5,None]==[11,12]
            assert ((trace[:,:,8:10]+np.cumsum(meals,1))==x["stock"][:,None,:]).all()
            eq(trace[:,:2,12],x["due"])
            eq(trace[:,2:,12]>0,meals[:,:-2].any(2))
    print(counts)
    data = read(OUT/"events.csv")
    assert len(data)==counts["forks"]
    rows = []
    for group in ("initial","replication","all"):
        g = [r for r in data if r["group"]==group or group=="all"]
        for label,sub in (("eligible",g),("paired",[r for r in g if int(r["pair"])]),
                          ("exact",[r for r in g if int(r["exact"])])):
            row = dict(group=group,condition=label,events=len(sub),
                       histories=len({(x["seed"],x["arm"],x["id"]) for x in sub}))
            for side in ("main","alt"):
                n = Counter(int(x[side]) for x in sub)
                row.update({side+"_"+k:n[v] for k,v in (("two",2),("four",4),("stopped",0),("open",-1))})
                row[side+"_longer"]=sum(q for k,q in n.items() if k>4)
            rows.append(row)
    csvout(OUT/"counts.csv",rows)
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"routes_audit.py",*OUT.glob("*.csv")])
    check_snapshot(OUT/"end.sha256")


if __name__=="__main__":
    audit()
