"""Check derived tables and embedded stories against the sealed primary results."""
import json

from visit_base import (ROOT,OUT,PLAN,CODE,BASELINE,ADULT,RECORDED,SCORED,
                        np,read,check_snapshot,eq,snapshot,csvout)
from visit_view import render


def meals():
    """Descriptive split by the timing of the next meal, after the primary score."""
    rows = read(OUT/"path_details.csv")
    out = []
    for g in ("initial","replication","pooled"):
        sample = [r for r in rows if (g=="pooled" or g==r["group"]) and int(r["feedback"])]
        assert all(int(r["matched_meals"]) for r in sample)
        for timing,sign in (("earlier",1),("same",0),("later",-1)):
            used = [r for r in sample if np.sign(int(r["early_minutes"]))==sign]
            item = dict(group=g,meal=timing,n=len(used),already_low=sum(float(r["live_before"])<34 for r in used))
            for label,k in (("day","first_cost"),("low","first_low"),("visit","gain")):
                diff = np.array([float(r[k]) if k=="gain" else
                                 float(r["replay_"+k])-float(r["live_"+k]) for r in used])
                for suffix,direction in (("better",1),("equal",0),("worse",-1)):
                    item[label+"_"+suffix] = int((np.sign(diff)==direction).sum())
            out.append(item)
    csvout(OUT/"meals.csv",out)


def seal():
    end = OUT/"end.sha256"
    for lock in (PLAN,CODE,BASELINE,ADULT,RECORDED,SCORED,end):
        check_snapshot(lock)
    counts = read(OUT/"paths.csv")
    totals = read(OUT/"opportunities.csv")
    rates = read(OUT/"rates.csv")
    people = read(OUT/"people.csv")
    data = json.loads((OUT/"examples.json").read_text(encoding="utf8"))
    assert len(counts)==3 and len(people)==1152 and len(data["rows"])==2
    assert render(data)==(OUT/"004-E.html").read_text(encoding="utf8")
    for r in counts:
        g = r["group"]
        t, = [x for x in totals if x["group"]==g and x["subset"]=="all"]
        part = [x for x in people if g=="pooled" or x["group"]==g]
        assert len(part)==int(t["n"])
        for k in ("received","eligible","changed","returned","elder_dist","strict","both_mass"):
            assert int(t[k])==int(r[k])==sum(int(x[k]) for x in part)
        for k in ("initiated","adjusted","now","feedback","feedback_now"):
            z, = [x for x in rates if x["group"]==g and x["subset"]=="all" and x["metric"]==k]
            assert int(r[k])==int(z["count"])==sum(int(x[k]) for x in part)
        assert int(r["feedback"])<=int(r["adjusted"])<=int(r["initiated"])
        assert int(r["low_replaced"])<=int(r["low_sensitive"])<=int(r["low_seeing"])<=int(r["low_ticks"])
        for stage,denom in (("next","matched_meals"),("first","feedback")):
            assert sum(int(r[stage+"_"+k]) for k in ("better","same","worse"))==int(r[denom])
    for i,g in enumerate(("initial","replication")):
        axes = [x[i+1] for x in data["funnel"]]
        assert all(a>=b for a,b in zip(axes,axes[1:]))
        row = data["rows"][i]
        assert row["opportunity"]==axes[0] and row["strict"]==axes[-1]
        matched = [x for x in people if x["group"]==g]
        assert row["n"]==len(matched)
        np.testing.assert_allclose(row["gain"],np.mean(
             [float(x["replay_all_cost"])-float(x["live_all_cost"]) for x in matched]),atol=1.e-14)
    for g,group in enumerate(data["groups"]):
        for case in group["cases"]:
            seq = [s["tick"] for s in case["steps"]]
            assert seq==sorted(set(seq))
            if not g:
                eq(np.diff(seq),[1,1])
            for step in case["steps"]:
                for panel in (step["left"],step["right"]):
                    assert 0<=panel["start"]<25 and 0<=panel["end"]<25
    meals()
    files = [end,*(ROOT/x for x in ("visit_retrace.py","visit_paths.py","visit_examples.py",
                                     "visit_view.py","visit_seal.py")),
             *(OUT/x for x in ("paths.csv","path_details.csv","meals.csv","examples.json","004-E.html"))]
    if (OUT/"retrace.csv").exists():
        files.append(OUT/"retrace.csv")
    dest = OUT/"supplement.sha256"
    if not dest.exists():
        snapshot(dest,files)
    check_snapshot(dest)
    print("Sealed",len(files),"files.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    seal()
