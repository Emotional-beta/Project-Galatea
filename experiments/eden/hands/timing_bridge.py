"""Descriptive linkage of the completed matched windows to their actual previous contacts."""
from timing import *
from collections import Counter


def main():
    check_snapshot(OUT/"end.sha256")
    roster = [x for x in read(B/"people.csv") if x["condition"]=="linked"]
    selected = [x for x in read(OUT/"events.csv") if x["source"]=="new"]
    rows = []
    for s,a in JOBS:
        name = token(s,a)
        r = [x for x in roster if int(x["seed"])==s and x["arm"]==a]
        eq([int(x["id"]) for x in r],np.arange(Y["n"]))
        z = readnp(target("linked")/"raw"/name)
        with np.load(branch(B,"linked")/"raw"/name) as prior:
            op,trace,drop = [np.concatenate((prior[k][:,-DAY:],z[k]),axis=1) for k in ("op","trace","drop")]
        for x in selected:
            if x["file"]!=name:
                continue
            i,j = int(x["id"]),int(x["tick"])-BEGIN+DAY
            assert drop[i,j-1]
            k = j-1
            while k>0 and op[i,k-1]>=0:
                k -= 1
            assert k>2
            acts = "".join(map(str,op[i,k:j]))
            label = "repeat" if acts==r[i]["pattern"] else "direct" if len(acts)==2 else "other"
            before = trace[i,k-1,6]
            low = float(x["energy"])<34
            pending = np.isin(trace[i,k-2:k,5],[11,12]).any()
            rows.append(dict(file=name,row=x["row"],id=i,tick=x["tick"],group=x["group"],
                     pattern=r[i]["pattern"],actions=acts,style=label,start_tick=int(x["tick"])-len(acts),
                     start_energy=before,incoming_at_start=int(pending),end_energy=x["energy"],
                     low=int(low),crossed=int(before>=34 and low),earlier=x["earlier"],saved=x["saved"]))
    assert len(rows)==len(selected)
    csvout(OUT/"preceding.csv",rows)
    for style in ("all","repeat","direct","other"):
        sub = [r for r in rows if style=="all" or r["style"]==style]
        print(style,len(sub),sum(r["low"] for r in sub),sum(r["crossed"] for r in sub),
              sum(int(r["earlier"]) for r in sub),sum(int(r["earlier"])*r["crossed"] for r in sub),
              Counter(r["incoming_at_start"] for r in sub if int(r["earlier"])))
    snapshot(OUT/"bridge.sha256",[ROOT/"timing_bridge.py",OUT/"end.sha256",OUT/"preceding.csv"])


if __name__=="__main__":
    main()
