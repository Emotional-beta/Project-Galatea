"""Post-hoc description of the two ticks after the early drop. No rollout."""
from routes import *
from collections import Counter


def describe():
    check_snapshot(OUT/"end.sha256")
    events = [r for r in read(OUT/"events.csv") if int(r["exact"])]
    out = []
    for name in sorted(set(x["file"] for x in events)):
        z = readnp(OUT/"paired"/name)
        p = Days.load(target("linked")/"body"/name)
        assert p.stop_cost==.1
        for r in events:
            if r["file"]!=name:
                continue
            i = int(r["row"])
            s,l = ("main_","alt_") if r["main"]=="2" else ("alt_","main_")
            assert z[s+"drop"][i,1] and z[l+"drop"][i,3]
            assert z[l+"d"][i,4]<=1 and not z[l+"holding"][i,4]
            near = int(float(r["energy"])<36 and not int(r["pending"]))
            a,b = int(r["two_meal"]),int(r["four_meal"])
            eat = int(a<=4)
            outside = int(z[s+"d"][i,4]>1)
            held = int(z[s+"holding"][i,4])
            code = "ate" if eat else ("away_held" if held and outside else
                    "held" if held else "away" if outside else "near_free")
            item = {k:r[k] for k in ("file","row","id","tick","energy","pending","group","fixed")}
            out.append(dict(**item,near=near,step5=code,early_basket=int(int(r["two_tray"])<=4),
                        two_d=int(z[s+"d"][i,4]),four_d=int(z[l+"d"][i,4]),two_held=held,
                        two_meal=a,four_meal=b,two_gain=r["two_gain"],four_gain=r["four_gain"],
                        meal_diff=10*(min(12,b)-min(12,a)),low_diff=int(r["four_low"])-int(r["two_low"]),
                        two_first_basket=int(a<=12 and int(r["two_tray"])==a),
                        four_first_basket=int(b<=12 and int(r["four_tray"])==b)))
    csvout(OUT/"step5.csv",out)
    table = []
    for label,rows in (("all",out),("near",[r for r in out if r["near"]])):
        for state in ("total","ate","near_free","away","held","away_held"):
            rr = [r for r in rows if r["step5"]==state or state=="total"]
            if not rr:
                continue
            row = dict(group=label,state=state,n=len(rr))
            for k in ("meal","low"):
                diff = [x[k+"_diff"] for x in rr]
                row[k+"_two"] = sum(d>0 for d in diff)
                row[k+"_tie"] = sum(d==0 for d in diff)
                row[k+"_four"] = sum(d<0 for d in diff)
            table.append(row)
            print(*row.values())
        print(label,"early basket",sum(x["early_basket"] for x in rows))
    csvout(OUT/"step5_counts.csv",table)
    snapshot(OUT/"trace.sha256",[OUT/"end.sha256",ROOT/"routes_trace.py",OUT/"step5.csv",
                  OUT/"step5_counts.csv",ROOT/"routes_view.py",OUT/"routes.html"])


if __name__=="__main__":
    describe()
