"""One paired estimate per participant, not per intervention or childhood."""
import csv
from mechanism import OUT,SEEDS,SETS,entry,np
from questions import COSTS,REGIMES,STEPS,TRANSFER

COHORTS={**SETS,"all":SEEDS}


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gap(x):
    y=np.asarray(x,float)*100
    m=y.mean()
    d=1.96*y.std(ddof=1)/np.sqrt(len(y))
    return dict(pp=m,lo=m-d,hi=m+d)


def load(name,seeds):
    a=[np.load(OUT/f"{name}-{s}.npz") for s in seeds]
    try:
        return {k:np.concatenate([r[k] for r in a]) for k in a[0].files}
    finally:
        for z in a:
            z.close()


def summary(cohort,name,step,mat,resolved,cost=1):
    p=mat[:,int(resolved)::2,:].astype(float).mean(1)
    row=dict(cohort=cohort,name=name,step=step,cost=cost,resolved=int(resolved),n=len(p),
             stop=p[:,0].mean(),repeat=p[:,1].mean(),other=p[:,2].mean(),
             flash=p[:,3].mean(),**gap(p[:,2]-p[:,3]))
    return row


def personal(seed):
    d={}
    with np.load(OUT/f"life-{seed}.npz") as z:
        for mode in ("mark","merge","none"):
            # Rows: arms, worlds, trips, islands, fields. Worlds 2 and 3 checked
            # for exact equality before compression, so stored just once.
            tracks=np.stack([z[f"{a}_{mode}_track"] for a in (0,1)])
            probes=np.stack([z[f"{a}_{mode}_belief"] for a in (0,1)])
            times=np.stack([z[f"{a}_{mode}_duration"] for a in (0,1)])
            for w in (0,1):
                path=tracks[:,w]
                first=path[:,24:40]
                last=path[:,-48:]
                a=probes[:,w,-1]
                result={}
                for key,rows in (("initial",first),("late",last)):
                    eligible=(rows[...,0]==0)&(rows[...,3]>0)
                    m=eligible.sum(1)
                    for k,title in enumerate(("plain","detour","switch")):
                        y=(eligible&(rows[...,1]==k)).sum(1)
                        rate=np.divide(y,m,out=np.full(m.shape,np.nan),where=m!=0)
                        result[key+"_"+title]=rate
                    result[key+"_no_dark"]=m==0
                result.update(start=path[:,0,:,3],alive=path[:,-1,:,4]>0,
                     energy=path[:,-1,:,4],fed=path[:,:,:,6].sum(1),
                     seconds=times[:,w],natural=a[:,:,1],pressed=a[:,:,2],
                     tried=((path[...,1]==2)&(path[...,3]>0)).any(1),
                     failures=((path[...,3]>0)&(path[...,2]==0)).sum(1))
                d[mode,w]={k:v.astype(float).mean(0) for k,v in result.items()}
    return d


def summarize_field():
    from first_move import STEPS as FIRST_STEPS
    first_moves=[]
    field=[]
    routes=[]
    contrasts=[]
    for label,seeds in COHORTS.items():
        start=load("first",seeds)
        for mode in ("use","locked"):
            a,b,c,d,e,f=start[mode+"_history"].mean(0)/192
            for t,step in enumerate(FIRST_STEPS):
                p=start[mode][:,t]
                skip,light,prop,blink=p.mean(0)
                first_moves.append(dict(cohort=label,name=mode,step=step,n=len(p),skip=skip,
                    light=light,brace=prop,random=blink,active=light+prop,
                    **gap(p[:,1:3].mean(1)-p[:,3]),tail_any=a,tail_flash=b,tail_second=c,
                    tail_other_unresolved=e/d,tail_fed=f,tail_net=10*f-a-c))
        z=load("route",seeds)
        for policy,mat in z.items():
            p=mat.diagonal(axis1=2,axis2=3)
            for j,first in enumerate(("light","brace")):
                routes.append(dict(cohort=label,policy=policy,first=first,n=len(p),
                                   lamp=p[:,j,0].mean(),indicator=p[:,j,1].mean(),
                                   common=p[:,j,2].mean(),correct=p[:,j].mean()))
        x=load("field",seeds)
        for locked in (0,1):
            def get(k):
                return np.stack([x[f"{a}_{locked}_{k}"] for a in (0,1)])
            p=get("prob").mean(0)
            ok=get("live")
            assert ok.all()
            late=get("late").sum((0,1))
            for first,state,other in (("light",0,2),("brace",2,1)):
                v=p[:,state]
                field.append(dict(cohort=label,locked=locked,first=first,n=len(p),other=v[:,other].mean(),
                            stop=v[:,0].mean(),repeat=v[:,3-other].mean(),flash=v[:,3].mean(),
                            tail_count=late[state].sum(),tail_other=late[state,other]/late[state].sum(),
                            **gap(v[:,other]-v[:,3])))
            contrasts.append(dict(cohort=label,locked=locked,**gap(p[:,2,1]-p[:,0,2])))
    write("field_choices",field)
    write("field_comparison",contrasts)
    write("routes",routes)
    write("first_move",first_moves)


def main():
    summarize_field()
    terminal,transfer,neural,tail,worlds,paired,curves,batches=[],[],[],[],[],[],[],[]
    life={s:personal(s) for s in SEEDS}
    for label,seeds in COHORTS.items():
        q=load("seek",seeds)
        extra=load("carry",seeds)
        nets={**load("net",seeds),**load("crossed",seeds)}
        n=len(q["locked"])
        for k in REGIMES:
            for resolved in (False,True):
                for j,cost in enumerate(COSTS):
                    terminal.append(summary(label,k,STEPS[-1],q[k+"_costs"][:,j],resolved,cost))
            for j,step in enumerate(STEPS):
                curves.append(summary(label,k,step,q[k][:,j],False))
        for k in (*REGIMES,"habit"):
            r=q[k+"_tail"]
            tail.append(dict(cohort=label,name=k,n=n,rounds=192,food=r[:,0].mean()/192,
                         buy=r[:,1].mean()/192,net=(r[:,0]*10-r[:,1]).mean()/192,
                         other=r[:,3].sum()/r[:,2].sum(),flash=r[:,4].sum()/r[:,2].sum()))
        for k in ("habit","discount","quick","separate","change"):
            x=q[k] if k=="habit" else extra[k]
            for j,step in enumerate(TRANSFER):
                transfer.append(summary(label,k,step,x[:,j],False))
        for k in ("visible","hidden","isolated","swapped","crossed"):
            for lock in (0,1):
                if k=="isolated" and not lock:
                    continue
                for resolved in (False,True):
                    neural.append(summary(label,k,lock,nets[k][:,lock],resolved))
        for a,b in (("use","locked"),("use","sham"),("bonus","locked")):
            x=q[a][:,-1,::2,2].mean(1)-q[b][:,-1,::2,2].mean(1)
            paired.append(dict(cohort=label,contrast=a+"-"+b,n=n,**gap(x)))
        for k in ("visible","crossed","isolated","swapped"):
            x=nets[k][:,1,::2,:].mean(1)
            paired.append(dict(cohort=label,contrast=k+"_other-repeat",n=n,**gap(x[:,2]-x[:,1])))
        x=nets["visible"][:,1,::2,2].mean(1)-nets["crossed"][:,1,::2,2].mean(1)
        paired.append(dict(cohort=label,contrast="normal-crossed_other",n=n,**gap(x)))
        life_set={}
        for mode,w in life[seeds[0]]:
            d={k:np.concatenate([life[s][mode,w][k] for s in seeds]) for k in life[seeds[0]][mode,w]}
            life_set[mode,w]=d
            worlds.append(dict(cohort=label,method=mode,world="lamp" if w==0 else "indicator_or_common",n=n,
                         **{k:np.nanmean(v) for k,v in d.items()}))
        for name,x in (("light_vs_indicator",life_set["mark",0]["late_switch"]-life_set["mark",1]["late_switch"]),
                       ("pool_vs_mark",life_set["merge",1]["late_switch"]-life_set["mark",1]["late_switch"])):
            ok=x[np.isfinite(x)]
            paired.append(dict(cohort=label,contrast=name,n=len(ok),**gap(ok)))
    for s in SEEDS:
        with np.load(OUT/f"seek-{s}.npz") as q:
            rec=dict(seed=s,n=len(q["use"]))
            for k in REGIMES:
                x=q[k][:,-1,::2]
                rec[k]=(x[:,:,2]-x[:,:,3]).mean()
        for k,tag in (("visible","net"),("crossed","crossed")):
            with np.load(OUT/f"{tag}-{s}.npz") as d:
                x=d[k][:,1,::2]
                rec[k]=(x[:,:,2]-x[:,:,1]).mean()
        batches.append(rec)
    for k,rows in (("worlds",worlds),("choices",terminal),("training",curves),("traces",tail),
                   ("habits",transfer),("neural",neural),("paired",paired),("batches",batches)):
        write(k,rows)


if __name__=="__main__":
    main()
