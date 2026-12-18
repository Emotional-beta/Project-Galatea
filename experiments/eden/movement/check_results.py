"""Recompute report counts from each per-life file and aggregate paired cohorts."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
GROUPS = defaultdict(list)


def check():
    GROUPS.clear()
    paths = sorted(ROOT.glob("*-??????.csv"))
    for path in paths:
        suite, seed = path.stem.rsplit("-", 1)
        with path.open(encoding="utf8") as f, np.load(path.with_suffix(".npz")) as z:
            for i, row in enumerate(csv.DictReader(f)):
                assert int(row["seed"]) == int(seed) and int(row["case"]) == i
                def x(k):
                    return z[f"{i}_{k}"]
                a, dead, eaten, food = x("alive"), x("death"), x("portions"), x("food")
                assert len(a)==1024 and (a==(dead==0)).all() and (eaten<=x("eaten")).all()
                measures = {
                    "n":len(a), "arrived":(x("arrival")>=0).sum(), "picked":(x("pick")>0).sum(),
                    "ate":(x("first")>0).sum(), "again":(eaten>=3).sum(), "alive":a.sum(),
                    "late8":(a & (x("late")>=8)).sum(), "food0":(food==0).sum(),
                    "live0":(a & (food==0)).sum(), "portions":eaten.sum(), "swallows":x("eaten").sum(),
                    "selective":(a & (x("late")>=8)&(4*x("late")>=3*x("late_eaten"))).sum(),
                    "alive256":(a|(dead>256)).sum(), "alive512":(a|(dead>512)).sum(),
                }
                assert np.array_equal(x("third")>0, eaten>=3)
                for k,v in measures.items():
                    if k in row:
                        assert int(row[k])==v,(suite,seed,i,k,v)
                if "alive_end" in row:
                    assert int(row["alive_end"])==a.sum()
                    assert (x("post_10_good")>=8).sum()==int(row["next10_8"])
                else:
                    assert int(row["late"])==measures["late8"]
                GROUPS[(suite,i)].append((row,measures))
    totals = []
    for (suite,i), paired in sorted(GROUPS.items()):
        assert len(paired)==2
        row = paired[0][0]
        info = {k:row.get(k,"") for k in ("name","model","mode","options","support","timing","replay",
                                          "order","delay","lag","jitter","switch")}
        counts = {k:sum(item[k] for _,item in paired) for k in paired[0][1]}
        totals.append(dict(suite=suite,case=i,**info,**counts,
                           life1=paired[0][1]["alive"],life2=paired[1][1]["alive"]))
    with (ROOT/"combined.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=totals[0])
        w.writeheader()
        w.writerows(totals)
    print(len(paths),"cohort files",len(totals),"conditions")


if __name__=="__main__":
    check()
