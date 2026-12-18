"""Check the primary records, combine cohorts and compute island-paired contrasts."""
import argparse
import csv
from pathlib import Path
import numpy as np
from islands import RESULTS, summarize
from study import ORIGINAL,HIDDEN,schedule
from predict import SEEDS
from evidence import FRESH
from change import BATCHES
from joint import SEEDS as JOINT

SERIES = {"classic":ORIGINAL,"sleep":ORIGINAL,"hidden":HIDDEN,"blind-sleep":HIDDEN,
          "stress":HIDDEN,"variable":HIDDEN,"predict":SEEDS,"timing":SEEDS,
          "birth":SEEDS,"last":SEEDS,"evidence":FRESH,"change":BATCHES,"joint":JOINT}


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_rows(path,rows):
    with Path(path).open("w",newline="",encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def diff(a,b,eligible):
    d = a[eligible].astype(float)-b[eligible]
    margin = 1.96 * d.std(ddof=1) / len(d)**.5
    return dict(pairs=len(d),a_only=int((d>0).sum()),b_only=int((d<0).sum()),
                change_pp=round(d.mean()*100,3),lo=round((d.mean()-margin)*100,3),
                hi=round((d.mean()+margin)*100,3))


def check(d,r,suite,seed):
    assert len(d["alive"])==1024
    assert np.all(d["eligible"] | ~d["at_risk"])
    assert np.all(d["at_risk"] | ~d["alive"])
    assert np.array_equal(d["death"]==0,d["alive"])
    assert np.array_equal(d["third"]>0,d["good"]>=3)
    assert np.array_equal(d["wrong"]+d["good"],d["attempts"])
    assert np.all(d["late"]<=d["late_eaten"])
    assert np.array_equal(d["end_energy"]>0,d["alive"])
    assert np.array_equal(d["alert"]>0,d["alarms"]>0)
    assert np.array_equal(d["late_select"],d["alive"]&(d["late"]>=4)&(4*d["late"]>=3*d["late_eaten"]))
    assert np.all(d["switch"]==256) if suite in ("classic","sleep") else np.array_equal(d["switch"],schedule(seed,1024))
    for k,v in summarize(d).items():
        assert r[k]==("" if v is None else str(v)),(suite,seed,r["case"],k,r[k],v)
    if r["mode"]=="reverse":
        assert np.array_equal(d["alt"],d["good"])
    if "paid_for_info" in d:
        assert np.all(d["paid_for_info"]<=d["different_if_blind"])


def aggregate(suite):
    seeds = SERIES[suite]
    raw = [load_rows(RESULTS/f"{suite}-{seed}.csv") for seed in seeds]
    detail = {}
    pooled = []
    optional = ("advised","changed_by_future","changed_by_prediction","info_chosen",
                "different_if_blind","paid_for_info")
    assert len(set(map(len,raw)))==1
    archives = [np.load(RESULTS/f"{suite}-{s}.npz") for s in seeds]
    columns = [[k.split("_",1)[1] for k in z.files if k.startswith("0_")] for z in archives]
    assert all(c==columns[0] for c in columns)
    try:
        eligible0, order0 = None,None
        for i,batch in enumerate(zip(*raw)):
            first = batch[0]
            label,mode = first["label"],first["mode"]
            arrs = []
            for r,seed,z in zip(batch,seeds,archives):
                assert int(r["case"])==i and int(r["seed"])==seed
                assert (r["label"],r["mode"],r["spec"])==(label,mode,first["spec"])
                d = {k:z[f"{i}_{k}"] for k in columns[0]}
                for k in optional:
                    if k in r and f"{i}_{k}" in z:
                        d[k] = z[f"{i}_{k}"]
                        assert int(r[k])==int(((d[k]>0)&d["eligible"]).sum())
                check(d,r,suite,seed)
                arrs.append(d)
            data = {k:np.concatenate([d[k] for d in arrs]) for k in arrs[0]}
            if eligible0 is None:
                eligible0,order0=data["eligible"],data["food"]
            assert np.array_equal(data["food"],order0)
            if suite!="birth":
                assert np.array_equal(data["eligible"],eligible0)
            summary = summarize(data)
            specials = {k:sum(int(r[k]) for r in batch) if k in first else "" for k in optional}
            detail[mode,label] = {k:data[k] for k in
                         ("eligible","alive","late_select","at_risk","food","death","first_alt","alert","third")}
            splits={f"batch{k+1}":batch[k]["alive"] if k<len(batch) else "" for k in range(4)}
            pooled.append(dict(suite=suite,case=i,label=label,mode=mode,**summary,**splits,**specials))
        return pooled,detail
    finally:
        for z in archives:
            z.close()


def comparisons(suite,detail):
    rows=[]
    # Contrast on pre-treatment cohort, never after selection by treatment.
    for mode in sorted(set(k[0] for k in detail)):
        labels=[l for m,l in detail if m==mode]
        pairs=[(x,labels[0]) for x in labels[1:]]
        for y in ("two","slow","half","surprise","blind6","pool_blind","pool1","half6","fast","fixed","cpblind","slow6","cp1",
                  "slow6_awake6","fast_awake6","slow6_awake24","fast_awake24"):
            if y in labels:
                pairs.extend((x,y) for x in labels if x!=y and (x,y) not in pairs)
        if suite in ("sleep","blind-sleep"):
            for key in ("S","L","M","F"):
                for x in labels:
                    pair=(x,x.replace(key+"1",key+"0"))
                    if x!=pair[1] and pair not in pairs:
                        pairs.append(pair)
        for x,y in pairs:
            a,b=detail[mode,x],detail[mode,y]
            eligible = a["eligible"] if suite!="birth" else np.ones_like(a["eligible"])
            for metric in ("alive","late_select"):
                stats=diff(a[metric],b[metric],eligible)
                rows.append(dict(suite=suite,mode=mode,a=x,b=y,outcome=metric,**stats))
    return rows


def factorial(suite,detail):
    rows=[]
    group={l:d for (_,l),d in detail.items()}
    for key in ("S","L","M","F"):
        for outcome in ("alive","late_select"):
            differences=[]
            for name,d in group.items():
                if key+"1" in name:
                    b=group[name.replace(key+"1",key+"0")]
                    differences.append((d[outcome].astype(float)-b[outcome])[d["eligible"]])
            assert len(differences)==8
            per_island=np.mean(differences,axis=0)
            margin=1.96*per_island.std(ddof=1)/len(per_island)**0.5
            rows.append(dict(suite=suite,factor=key,outcome=outcome,n=len(per_island),
                        change_pp=round(per_island.mean()*100,3),
                        lo=round((per_island.mean()-margin)*100,3),
                        hi=round((per_island.mean()+margin)*100,3)))
    return rows


def analyze(suites,write=True):
    totals,contrasts,factors=[],[],[]
    for suite in suites:
        pooled,d = aggregate(suite)
        print(suite,len(pooled),pooled[0]["eligible"],flush=True)
        totals.extend(pooled)
        contrasts.extend(comparisons(suite,d))
        if suite in ("sleep","blind-sleep"):
            factors.extend(factorial(suite,d))
        if suite in ("classic","hidden"):
            # Identical choices in this world do not separate curiosity from switching.
            a,b=d["reverse","two"],d["reverse","switch"]
            print("same endpoint for alternate/less sampled:", (a["death"]==b["death"]).sum())
    if write:
        save_rows(RESULTS/"pooled.csv",totals)
        save_rows(RESULTS/"contrasts.csv",contrasts)
        save_rows(RESULTS/"sleep-factors.csv",factors)
    return totals,contrasts,factors


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("suites",nargs="*")
    args=p.parse_args()
    analyze(args.suites or SERIES,write=not args.suites)
