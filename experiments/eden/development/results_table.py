"""Paired estimands on the registered cohort. Probabilities and draws are separate."""
from sensitivity import *
import csv


def write(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def interval(values):
    """One paired response per island. Report in percentage points."""
    d=100*np.asarray(values,dtype=float)
    m=d.mean()
    width=1.96*d.std(ddof=1)/np.sqrt(len(d))
    return dict(pp=m,lo=m-width,hi=m+width)


def double(arr):
    # Rows are individuals. Axis 1 is history, last axis is normal then miss.
    change=arr[:,:,1]-arr[:,:,0]
    means=100*arr.mean(0)
    return dict(n=len(arr),s_ok=means[0,0],s_bad=means[0,1],r_ok=means[1,0],r_bad=means[1,1],
                **interval(change[:,1]-change[:,0]))


def extract(suite,seeds):
    rows=[]
    for seed in seeds:
        with np.load(OUT/f"{suite}-{seed}.npz") as z:
            rows.append({k:z[k] for k in z.files})
    return rows


def pooled():
    f=extract("orchard",SEEDS)
    m=extract("motion",SEEDS)
    for d,motion in zip(f,m):
        idx=np.flatnonzero(d["eligible"])
        np.testing.assert_array_equal(idx,motion["ids"])
        assert np.all(d["living"][idx])
        for lab in JUVENILE:
            seq=d[lab+"_history"]
            assert (seq.sum(1)==52).all() and seq[:,-8:].all()
            for mode in ("normal","once","reverse"):
                prefix=lab+"_"+mode+"_"
                assert np.all((d[prefix+"energy_end"]>0)==d[prefix+"alive"])
                assert np.all((motion[prefix+"energy"]>0)==motion[prefix+"alive"])
                assert np.all(d[prefix+"alt"]==(d["u"][idx]<d[prefix+"p"]))
                assert (d[prefix+"good"]<=d[prefix+"attempts"]).all()
                assert (motion[prefix+"good"]<=motion[prefix+"ate"]).all()
                assert np.allclose(np.clip(d[prefix+"energy"]-8*24+10*d[prefix+"good"],0,160),
                                   d[prefix+"energy_end"])
    print("birth, 256 s, admitted",len(f)*N,sum(x["living"].sum() for x in f),sum(x["eligible"].sum() for x in f))
    decisions=[]
    effects=[]
    for stage,batch in (("paced",f),("moving",m)):
        for seed,g in list(zip(SEEDS,[[a] for a in batch]))+[("all",batch)]:
            def get(lab,mode,key):
                return np.concatenate([d[f"{lab}_{mode}_{key}"] for d in g])
            for mode in ("normal","once","reverse"):
                surv=[]
                for lab in JUVENILE:
                    def val(k):
                        return get(lab,mode,k)
                    v=val("alive")
                    surv.append(v.astype(float))
                    a=val("alt")
                    moving=stage=="moving"
                    reached=val("when")>0 if moving else np.ones_like(a)
                    assert np.all(~a|reached)
                    decisions.append(dict(stage=stage,batch=seed,mode=mode,group=lab,n=len(v),
                          reached=reached.sum(),alt=a.sum(),alt_pct=100*a.mean(),alive=v.sum(),alive_pct=100*v.mean(),
                          p="" if moving else 100*val("p").mean(),familiar="" if moving else val("seen").mean(),
                          novel="" if moving else val("new").mean(),avg_good=val("good").mean()))
                effects.append(dict(stage=stage,batch=seed,outcome="survival",mode=mode,n=len(v),
                                    **interval(surv[1]-surv[0])))
            for metric in (("alt",) if stage=="moving" else ("p","alt")):
                a=np.array([[get(lab,mode,metric) for mode in ("normal","once")] for lab in JUVENILE],float).transpose(2,0,1)
                d=double(a)
                effects.append(dict(stage=stage,batch=seed,outcome=metric,mode="interaction",
                                    **{k:d[k] for k in ("n","pp","lo","hi")}))
    write("outcomes",decisions)
    write("effects",effects)
    for r in decisions+effects:
        if r["batch"]=="all":
            print(*r.values())


def sensitivities():
    rows=[]
    for stage,seeds in (("paired",SEEDS),("irregular",HELD)):
        records=extract("probe",seeds)
        for k in records[0]:
            if not k.startswith("runs_"):
                continue
            code=k[5:]
            a=np.stack([np.concatenate([d[lab+"_"+code] for d in records]) for lab in JUVENILE],1)
            rows.append(dict(stage=stage,code=code,**double(a)))
        for same in (True,False):
            a=np.stack([np.concatenate([d[lab+"_base"][(d["first"]==d["new"])==same] for d in records]) for lab in JUVENILE],1)
            rows.append(dict(stage=stage,code="motor_same" if same else "motor_opposite",**double(a)))
    write("sensitivity",rows)


if __name__=="__main__":
    pooled()
    sensitivities()

