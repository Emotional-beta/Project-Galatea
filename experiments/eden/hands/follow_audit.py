"""Summarize completed lives and check time, archive and diagnostic links without advancing them."""
from follow import (B,OUT,DAY,DAYS,TEST,END,BEGIN,JOBS,COMMON,CODE,LOCK,ROOT,branch,restore,
                    read,readnp,check_snapshot,token,digest,eq,np,csvout,snapshot,Days,stream,sight,source)
from follow_score import WEEK,events,anchor
from collections import Counter


def audit():
    check_snapshot(CODE)
    check_snapshot(LOCK)
    people = read(OUT/"people.csv")
    rows = [x for x in people if x["condition"]=="linked"]
    records = {(x["file"],x["condition"]):x for x in read(OUT/"archives.csv")}
    assert len(rows)==1152 and len(records)==45
    paths = []
    days = []
    pivots = []
    for s,a in JOBS:
        name = token(s,a)
        subset = [x for x in rows if int(x["seed"])==s and x["arm"]==a]
        eq([int(x["id"]) for x in subset],np.arange(128))
        prior = readnp(branch(B,"linked")/"raw"/name)
        for c in ("linked","masked","frozen","short","split"):
            r = records[name,c]
            f = branch(OUT,c)
            for part in ("body","tool","raw"):
                assert digest(f/part/name)==r[part+"_hash"]
            assert r["code"]==digest(CODE) and int(r["tick"])==END
            p = Days.load(f/"body"/name)
            state = readnp(f/"tool"/name)
            assert state["body_hash"]==r["body_hash"] and state["observation_hash"]==r["sight_hash"]
            ef = COMMON/sight(c)/name
            assert digest(ef)==r["sight_hash"]
            restore(p,state,readnp(ef),c)
            eq(p.y.at,2515200)
            assert p.alive.all() and p.tick==4032
            if c not in ("linked","masked","frozen"):
                continue
            z = readnp(f/"raw"/name)
            op,drop,prob,draw,need,full,eat = [stream(prior,z,k) for k in
                                                ("op","drop","prob","draw","need","full","eat")]
            if c=="linked":
                ref = prob
                eq(z["trace"][:,-1,6],p.y.energy)
            if c=="masked":
                eq(state["hide"],[int(r["linked_omit"])+1 if int(r["eligible"]) else -1 for r in subset])
            for i,x in enumerate(subset):
                pat = x["pattern"]
                ev = events(op[i],drop[i],pat)
                if c=="linked" and int(x["eligible"]):
                    j = int(x["next_tick"])
                    h = int(x["linked_omit"])+1
                    assert drop[i,h-TEST]
                    ready = np.flatnonzero(eat[i,h-TEST+1:])
                    end = j if j>=0 else END
                    pivot = int(pat[0]==pat[2])
                    assert pat[pivot]!=pat[pivot+2]
                    k = j+pivot-TEST
                    at = j>=0 and k<op.shape[1] and (not pivot or op[i,k-1]==int(pat[0])) and prob[i,k].sum()>0
                    val = prob[i,k] if at else [0.,0.,0.]
                    pivots.append(dict(seed=s,arm=a,id=i,group=x["group"],pattern=pat,
                       entry=x["entry_omit"],novel=x["novel"],copy=x["linked_copy"],drop_tick=h,
                       ate_tick=h+1+int(ready[0]) if len(ready) else -1,
                       next_tick=j,next_ops=x["next_ops"],at_choice=int(at),
                       pivot_tick=j+pivot if at else -1,
                       shorter=val[int(pat[pivot+2])],longer=val[int(pat[pivot])],
                       equal_positive=int(at and abs(val[0]-val[1])<1e-12 and val[0]>1/6+1e-8),
                       idle=val[2],draw=draw[i,k] if at else "",need=need[i,k] if at else "",
                       later_direct=x["ever_direct"],later_copy=x["ever_again"]))
                if not (int(x["entry_omit"]) or int(x["fixed"])):
                    continue
                for j,seq,ok,m,d in ev:
                    if c=="frozen" and j<BEGIN:
                        continue
                    start = j-TEST
                    clock = (480+10*(j%DAY))%1440
                    paths.append(dict(seed=s,arm=a,id=i,condition=c,pattern=pat,fixed=x["fixed"],
                       day=j//DAY+1,tick=j,clock=f"{clock//60:02}:{clock%60:02}",ops=seq,
                       fruit=int(ok),copied=int(m),direct=int(d),need=need[i,start],
                       turn=prob[i,start,0],pull=prob[i,start,1],draw=draw[i,start]))
        for x in read(OUT/"days"/(name+".csv")):
            if x["condition"]=="linked":
                days.append(x)
    assert len(days)==1152*DAYS
    totals = []
    for day in range(663,684):
        sub = [x for x in days if int(x["day"])==day]
        totals.append(dict(day=day,active=sum(int(x["attempts"])>0 for x in sub),
                **{k:sum(int(float(x[k])) for x in sub) for k in
                   ("attempts","direct","copies","drop","tray","meals","calories","full","offers")}))
    csvout(OUT/"calendar.csv",totals)
    csvout(OUT/"paths.csv",paths)
    csvout(OUT/"next.csv",pivots)
    print('events',len(pivots),'equal above baseline',sum(x["equal_positive"] for x in pivots),
          'at comparison',sum(x["at_choice"] for x in pivots))
    for group in ("initial","replication"):
        print(group,Counter((x["entry_omit"],x["novel"],x["returned"]) for x in rows
                                   if x["group"]==group and int(x["eligible"])))
    assert sum(int(r["n"]) for r in read(OUT/"elders.csv"))==5091
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"follow_audit.py",*OUT.glob("*.csv"),
             *OUT.glob("days/*.csv"),*OUT.glob("bouts/*.csv")])


if __name__=="__main__":
    audit()
