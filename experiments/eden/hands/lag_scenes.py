"""Compare realised outcomes for the two completed histories at their first different tool action."""
from lag import *

def run():
    check_snapshot(OUT/"end.sha256")
    rows = read(OUT/"scenes.csv")
    cases = []
    for seed,arm in JOBS:
        name = token(seed,arm)
        zs = [readnp(target(c)/"raw"/name) for c in ("linked","previous")]
        for j in range(0,len(rows),2):
            x,y = sorted(rows[j:j+2],key=lambda r:r["reading"])
            if int(x["seed"])!=seed or x["arm"]!=arm:
                continue
            assert x["tick"]==y["tick"] and x["id"]==y["id"]
            i,k = int(x["id"]),int(x["tick"])-BEGIN
            pat = x["pattern"]
            pair = bool(pat) and {x["segment"],y["segment"]}=={pat,pat[2:]}
            e,t = [z["trace"][i,k:k+H] for z in zs]
            record = dict(seed=seed,arm=arm,id=i,tick=x["tick"],fixed=x["fixed"],pattern=pat,
                 new=x["segment"],previous=y["segment"],pair=int(pair),steps=len(e),
                 energy_equal=int(np.array_equal(e[:,6],t[:,6])),
                 pressure_equal=int(np.array_equal(e[:,7],t[:,7])))
            for c,z in zip(("new","old"),zs):
                for v in ("drop","eat"):
                    future = np.flatnonzero(z[v][i,k:])
                    record[c+"_"+v] = int(future[0])+k+BEGIN if len(future) else -1
            cases.append(record)
    csvout(OUT/"consequences.csv",cases)
    for sub in (cases,[x for x in cases if x["pair"]]):
        print(len(sub),sum(r["steps"]==H for r in sub),sum(r["energy_equal"] for r in sub),
               sum(r["pressure_equal"] for r in sub),sum(r["new_eat"]==r["old_eat"] and r["new_eat"]!=-1 for r in sub),
               sum(r["new_eat"]==-1 or r["old_eat"]==-1 for r in sub))
    print([r for r in cases if r["pair"] and r["fixed"]=='1'])
    snapshot(OUT/"scenes.sha256",[ROOT/"lag_scenes.py",OUT/"end.sha256",OUT/"consequences.csv"])

if __name__=="__main__":
    run()
