"""Post-run localization only. Read saved forecasts. No simulation or policy changes."""
from feel import *
from collections import defaultdict,Counter


def main():
    check_snapshot(OUT/"end.sha256")
    results = []
    diff_index = {(int(x["seed"]),x["arm"],int(x["id"])):int(x["tick"])
                  for x in read(OUT/"changes.csv")}
    for s,a in JOBS:
        name = token(s,a)
        f = target("linked")
        r = readnp(f/"predict"/name)["rows"]
        z = readnp(f/"raw"/name)
        pairs = defaultdict(lambda:[[],[]])
        for x in r[r["best"]&r["paired"]]:
            pairs[int(x["id"]),int(x["tick"])][x["action"]].append(x)
        for (i,t),options in pairs.items():
            j = t-BEGIN
            if j+2>END-BEGIN:
                continue
            compare = [np.mean([x["curve"][:2,0] for x in part],axis=0) for part in options]
            measured = z["trace"][i,j:j+2,6]
            arrival = z["trace"][i,j:j+2,12].sum()
            gap = float(np.abs(compare[0]-compare[1]).max())
            first = int(t==diff_index.get((s,a,i)))
            results.append(dict(seed=s,arm=a,id=i,tick=t,first=first,
                prior_gain=arrival,difference=gap,turn0=compare[0][0],pull0=compare[1][0],
                actual0=measured[0],turn1=compare[0][1],pull1=compare[1][1],actual1=measured[1]))
    csvout(OUT/"lag.csv",results)
    for rows in (results,[r for r in results if r["first"]]):
        print(len(rows),Counter((x["prior_gain"]>0,x["difference"]>1e-5) for x in rows),
          sum(x["difference"]>=10 for x in rows))
    snapshot(OUT/"lag.sha256",[ROOT/"feel_lag.py",OUT/"end.sha256",OUT/"lag.csv"])


if __name__=="__main__":
    main()
