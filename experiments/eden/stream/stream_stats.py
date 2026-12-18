"""Paired island estimates. Each island, not each branch or second, is one unit."""
import csv
from evaluate_stream import OUT,SETS,REPEAT,POLICIES,CASES,np


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load(tag,seeds):
    records=[]
    for s in seeds:
        with np.load(OUT/f"{tag}-{s}.npz") as d:
            records.append(dict(d))
    return records


def ci(x):
    x=np.asarray(x,float)*100
    center=x.mean()
    r=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(pp=center,lo=center-r,hi=center+r)


def summarize():
    initiative=[]
    model,life,contrast,curve,pace,contact,byseed=[],[],[],[],[],[],[]
    for cohort,seeds in SETS.items():
        main=load("island",seeds)
        def get(k,axis=0):
            return np.concatenate([v[k] for v in main],axis=axis)
        n=len(get("change_last"))
        for seed,z in zip(seeds,main):
            byseed.append(dict(cohort=cohort,seed=seed,n=len(z["change_last"]),
                               correct=z["change_last"][:,0].mean(),recovery=z["change_recovery"][:,0].mean(),
                               memory=z["memory_recovery"][:,0].mean(),detected=(z["change_trigger"]>=0).mean(),
                               control=(z["stable_trigger"]>=0).mean(),
                               live=z["detect_live"].mean(),without=z["memory_live"].mean()))
        for k in CASES:
            alarm=get(k+"_trigger")
            vals=alarm[alarm>=0]
            rec=dict(cohort=cohort,kind=k,n=n)
            for f in ("first64","before","recovery","later","last","brier"):
                rec[f]=get(k+"_"+f)[:,0].mean()
            model.append(dict(**rec,identified=get(k+"_identified0").sum(),tree=get(k+"_last")[:,1].mean(),
                        tree_match=get(k+"_identified1").sum(),warn=len(vals),
                        median=np.median(vals) if len(vals) else "",ever=(get(k+"_alarms")[:,0]>0).sum()))
        for i in range(-32,161):
            rec=dict(cohort=cohort,relative=i)
            for k in ("change","memory","stable","now"):
                rec[k]=sum(len(z["change_last"])*z[k+"_curve"][i+32] for z in main)/n
            curve.append(rec)
        for k in POLICIES+tuple(CASES)[3:]:
            alive=get(k+"_live",1)
            life.append(dict(cohort=cohort,method=k,n=n,scatter=alive[0].sum(),cluster=alive[1].sum(),
                     both=alive.all(0).sum(),rate=alive.mean(),at256=get(k+"_at256",1).mean(),
                     at512=get(k+"_at512",1).mean(),seconds=get(k+"_seconds",1).mean(),meals=get(k+"_meals",1).mean()))
        def diff(k,x):
            assert len(x)==n
            contrast.append(dict(cohort=cohort,test=k,n=n,**ci(x)))
        for a,b in (("detect","memory"),("detect","alone"),("detect","now")):
            diff(a+"-"+b,get(a+"_live",1).mean(0)-get(b+"_live",1).mean(0))
        diff("detect-memory_64",get("change_recovery")[:,0]-get("memory_recovery")[:,0])
        diff("detect-now_last",get("change_last")[:,0]-get("now_last")[:,0])
        diff("detect-trigger",1.*(get("change_trigger")>=0)-(get("stable_trigger")>=0))
        main=load("pace",seeds)
        for label in ("jitter","stable","null","change"):
            for k in (("detect","pooled","steady") if label=="jitter" else ("detect","pooled")):
                name=label+"_"+k+"_"
                for wait in (8,3):
                    data=get(name+str(wait),2)
                    alive=data[:,0]
                    pace.append(dict(cohort=cohort,kind=label,method=k,cost=wait,n=n,
                             acc=get(name+"acc").mean(),loss=get(name+"loss").mean(),
                             scatter=alive[0].sum(),cluster=alive[1].sum(),live=alive.mean(),food=data[:,2].mean()))
                diff(name+"3-8",get(name+"3",2)[:,0].mean(0)-get(name+"8",2)[:,0].mean(0))
        main=load("contact",seeds)
        for label in ("stable","change","null"):
            for known in (0,1):
                for cost in (8,3):
                    name=f"{label}_{known}_{cost}_"
                    natural=get(name+"0",2)
                    diagnostic=get(name+"1",2)
                    live=natural[:,0]
                    contact.append(dict(cohort=cohort,kind=label,known=known,cost=cost,n=n,
                                scatter=live[0].sum(),cluster=live[1].sum(),rate=live.mean(),
                                opening=(diagnostic[:,4]/diagnostic[:,3]).mean(),meals=natural[:,2].mean()))
            diff(label+"_touch3-8",get(label+"_0_3_0",2)[:,0].mean(0)-get(label+"_0_8_0",2)[:,0].mean(0))
    main=load("mixed",REPEAT)
    mix=[]
    for k in ("fast","broad","learn"):
        for wait in (8,3):
            v=get(k+"_"+str(wait),2)
            mix.append(dict(cohort="new",method=k,cost=wait,n=v.shape[2],scatter=v[0,0].sum(),cluster=v[1,0].sum(),
                      live=v[:,0].mean(),**{j:get(k+"_"+j).mean() for j in ("acc","loss","fixed","variable")},
                      share_fixed=get("share_fixed").mean(),share_variable=get("share_variable").mean()))
    for k in ("fast","broad"):
        diff("mixed_learn-"+k,get("learn_acc")-get(k+"_acc"))
        diff("mixed_live3-"+k,get("learn_3",2)[:,0].mean(0)-get(k+"_3",2)[:,0].mean(0))
    for cohort,seeds in SETS.items():
        main=load("initiative",seeds)
        n=get("change_learn",1).shape[1]
        for kind in (("change","null") if cohort=="first" else ("change","null","mix")):
            for method in ("stay","go","coin","learn"):
                z=get(kind+"_"+method,1)
                live=z[:,:,0]
                a,b,c,d=z.sum((0,1))[1:5]
                initiative.append(dict(cohort=cohort,kind=kind,method=method,n=n,scatter=live[0].sum(),
                    cluster=live[1].sum(),rate=live.mean(),early_fast=1-b/a,late_fast=1-d/c,
                    early_count=a,late_count=c))
            diff(kind+"_rest_learn-coin",get(kind+"_learn",1)[:,:,0].mean(0)-get(kind+"_coin",1)[:,:,0].mean(0))
    write("initiative",initiative)
    for name,rows in (("forecast",model),("survival",life),("contrasts",contrast),("curve",curve),
                      ("pace",pace),("contact",contact),("mixed",mix),("batches",byseed)):
        write(name,rows)


if __name__=="__main__":
    summarize()
