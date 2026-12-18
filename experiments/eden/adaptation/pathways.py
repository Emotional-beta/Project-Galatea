"""Trace changes in behavior on a fixed, pre-intervention denominator."""
from analyze import load_rows, save_rows, RESULTS, FRESH
import numpy as np


def records():
    arms=("original","two","single","blind6","look6","fast")
    rows=[]
    for seed in FRESH:
        data=load_rows(RESULTS/f"evidence-{seed}.csv")
        with np.load(RESULTS/f"evidence-{seed}.npz") as z:
            for label in arms:
                i=next(r["case"] for r in data if r["mode"]=="reverse" and r["label"]==label)
                def a(key):
                    return z[f"{i}_{key}"]
                cohort=a("eligible")
                live=a("at_risk")
                first=a("first_paid") if f"{i}_first_paid" in z.files else np.zeros_like(a("switch"))
                assert np.all((first==0)|(first>a("switch")))
                for group in (0,1):
                    chosen=cohort&(a("food")==group)
                    rows.append(dict(seed=seed,label=label,old=group,eligible=int(chosen.sum()),
                        start=int((live&chosen).sum()),picked=int(((a("first_pick")>0)&chosen).sum()),
                        ate=int(((a("first_alt")>0)&chosen).sum()),
                        three=int(((a("third")>0)&chosen).sum()),stable_late=int((a("late_select")&chosen).sum()),
                        alive=int((a("alive")&chosen).sum()),pay=int(((first>0)&chosen).sum()),
                        early_pay=int(((first>0)&(first<=a("switch")+30)&chosen).sum()),
                        pay_before_alt=int(((first>0)&((a("first_alt")==0)|(first-a("switch")<a("first_alt")))&chosen).sum()),
                        pay_survive=int(((first>0)&chosen&a("alive")).sum())))
    for label in arms:
        select=[r for r in rows if r["label"]==label and r["seed"]!="all"]
        totals={k:sum(r[k] for r in select) for k in select[0] if k not in ("seed","label","old")}
        rows.append(dict(seed="all",label=label,old="both",**totals))
        print(label,totals)
    save_rows(RESULTS/"pathways.csv",rows)


if __name__=="__main__":
    records()

