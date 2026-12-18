"""One observation per newborn within every paired analysis."""
import csv
from concurrent.futures import ProcessPoolExecutor
from free_play import (np,OUT,BASE,ALL,SEEDS,ARMS,N)
from grow import SETS,PERIOD,STEPS

WINDOWS={"start":(0,30),"early":(0,240),"middle":(240,480),"late":(480,720),"full":(0,720)}
FIELDS=("old","target","random","rest","vs_old","vs_random","back","stay","play","tried")
CONTRAST={"stable_effect":(1,-1,0,0,0),"change_effect":(0,0,1,-1,0),
          "interaction":(-1,1,1,-1,0),"change_stable":(-1,0,1,0,0),
          "stable_naive":(1,0,0,0,-1),"change_naive":(0,0,1,0,-1)}


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ci(values):
    x=100*np.asarray(values,float)
    m=x.mean()
    d=1.96*x.std(ddof=1)/len(x)**.5
    return dict(pp=m,lo=m-d,hi=m+d)


def activity(a):
    old,target,random,rest=[(a==j).mean(1) for j in range(4)]
    seen=(a[:,:-1]==1).cumsum(1)>0
    back=(seen&(a[:,:-1]!=1)&(a[:,1:]==1)).mean(1)
    stay=((a[:,:-1]==1)&(a[:,1:]==1)).mean(1)
    return np.stack([old,target,random,rest,target-old,target-random,back,stay,1-rest,target>0],1)


def report(seed):
    out={}
    with np.load(OUT/f"child-{seed}.npz") as z:
        slots=z["slot"]
        for name in ARMS:
            a=z[name+"_code"]
            tree=slots[np.arange(N)[:,None],a&3]
            hit=(a>>3)&1
            quick=(a>>4)&1
            for window,start,stop in (("full",0,STEPS),("first",0,PERIOD),("last",STEPS-PERIOD,STEPS)):
                ix=np.s_[:,start:stop]
                out[name,window]=np.stack([hit[ix].mean(1),quick[ix].mean(1),
                                  (tree[ix]==0).mean(1),(tree[ix]==1).mean(1),(tree[ix]==2).mean(1),
                                  (quick[ix]!=hit[ix]).mean(1)],1)
            out[name,"curve"]=hit.reshape(N,-1,PERIOD).mean(1)
        for i in (0,2):
            early=lambda k:(z[k+"_code"]>>4)&1
            np.testing.assert_array_equal(early(ARMS[i]),early(ARMS[i+1]))
    with np.load(OUT/f"play-{seed}.npz") as z:
        for phase,key,names in (("first","probe",BASE),("second","check",ALL)):
            for name in names:
                a=z[name+"_"+phase]
                probe=z[name+"_"+key]
                out[name,phase,"probe"]=probe
                for w,(u,v) in WINDOWS.items():
                    out[name,phase,w]=activity(a[:,u:v])
                out[name,phase,"trend"]=np.stack([activity(x) for x in np.split(a,6,1)],1)
    return out


def main():
    life,measures,checks,curves,batches,accuracy=[],[],[],[],[],[]
    with ProcessPoolExecutor(5) as pool:
        raw=dict(zip(SEEDS,pool.map(report,SEEDS)))
    for cohort,seeds in {**SETS,"all":SEEDS}.items():
        d={k:np.concatenate([raw[s][k] for s in seeds]) for k in raw[seeds[0]]}
        n=len(seeds)*N
        for name in ARMS:
            base=dict(cohort=cohort,n=n,arm=name)
            for w in ("full","first","last"):
                cols=("correct","early","reliable","partial","chance","different")
                life.append(dict(**base,window=w,**dict(zip(cols,d[name,w].mean(0)))))
            curve=d[name,"curve"].mean(0)
            for i in range(0,PERIOD,10):
                curves.append(dict(**base,start=i+1,end=i+10,correct=curve[i:i+10].mean()))
        for phase,names in (("first",BASE),("second",ALL)):
            for name in names:
                base=dict(cohort=cohort,n=n,phase=phase,arm=name)
                for k,(p,b) in enumerate(zip(d[name,phase,"probe"].astype(float).transpose(1,0,2,3),
                                         d[name,phase,"trend"].mean(0))):
                    acc=p[:,:,0].mean(0)
                    accuracy.append(dict(**base,end=(k+1)*120,**dict(zip(FIELDS,b)),old_acc=acc[0],
                        target_acc=acc[1],chance_acc=acc[2],mastered=(p[:,1,0]==1).mean(),brier=p[:,1,1].mean()))
                for w in WINDOWS:
                    x=d[name,phase,w]
                    measures.append(dict(**base,window=w,**dict(zip(FIELDS,x.mean(0))),
                                         prefer_both=((x[:,4]>0)&(x[:,5]>0)).mean()))
            for w in WINDOWS:
                for contrast,weights in CONTRAST.items():
                    z=sum(weight*d[name,phase,w] for weight,name in zip(weights,BASE) if weight)
                    for k in ("play","target","vs_old","vs_random","back"):
                        x=z[:,FIELDS.index(k)]
                        checks.append(dict(cohort=cohort,n=n,phase=phase,window=w,contrast=contrast,metric=k,**ci(x)))
                        if cohort=="all" and w in ("early","late"):
                            for s,y in zip(SEEDS,x.reshape(-1,N)):
                                batches.append(dict(seed=s,phase=phase,window=w,contrast=contrast,metric=k,pp=y.mean()*100))
    for name,items in (("orchard",life),("growth",curves),("time",measures),("intervals",checks),
                       ("curves",accuracy),("batches",batches)):
        write(name,items)


if __name__=="__main__":
    main()
