import csv
from probe import *


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def interval(x):
    v=100*x.astype(float)
    m=v.mean()
    d=1.96*v.std(ddof=1)/np.sqrt(len(x))
    return dict(pp=m,lo=m-d,hi=m+d)


def metrics(arm,seed):
    base=arm=="random"
    name="baseline" if base else "yard-"+arm
    with np.load(OUT/f"{name}-{seed}.npz") as z:
        a=z["before"]
        b=z["after"]
        y=b if base else z["swapped"]
    c,ok,top=candidate(a)
    r=np.arange(N)
    last=a[:,-1]
    item=c//2
    held=last[r,1+item]==-1
    target=last[r,3+c%2]
    dist=lambda x: abs(X[x]-X[target])+abs(Y[x]-Y[target])
    # Last non-rest gesture was a movement with the object towards but not onto the site.
    t=479-np.argmax(a[:,::-1,5]!=10,1)
    prev=a[r,np.maximum(0,t-1),0]
    approach=held&(a[r,t,5]<4)&(dist(last[:,0])>0)&(dist(prev)>dist(last[:,0]))
    j=np.arange(N)[:,None]
    def recovery(trace):
        first=np.argmax(trace[:,:,5]!=10,1)
        x=trace[r,first,0]
        return (dist(x)<dist(last[:,0])).astype(int)
    out=dict(c=c,ok=ok,top=top,hold=held,approach=approach,closer=recovery(b),
             old=next_basket(b,c),swap=next_basket(y,c),short=next_basket(y[:,:40],c),
             stratum=(last[:,3]==10).astype(int)*1000+item*100+held*25+last[:,0],
             moved=(a[:,:,5]<4).sum(1),take=(a[:,:,5]==9).sum(1),drop=(a[:,:,5]==4).sum(1),
             push=((a[:,:,5]>=5)&(a[:,:,5]<=8)).sum(1),idle=(a[:,:,5]==10).sum(1),
             ramp=a[:,:,7].sum(1),water=((a[:,:,8]>0)&(a[j,np.arange(480),1+a[:,:,6]]>=20)).sum(1),
             baskets=entries(a).sum((1,2)))
    if not base:
        with np.load(OUT/f"probe-{seed}.npz") as p:
            np.testing.assert_array_equal(p[arm+"_candidate"],np.where(ok,c,-1))
            for label in ("free","guide"):
                for flip in (0,1):
                    out[label+str(flip)]=p[f"{arm}_{label}_{flip}"]
    else:
        out["swap"]=np.where(out["old"]<0,-1,1-out["old"])
    return out


def main():
    records=[];actions=[];effects=[];batches=[]
    for arm in (*ARMS,"random"):
        raw=[metrics(arm,s) for s in SEEDS]
        for seed,d in zip(SEEDS,raw):
            ok=d["ok"]
            batches.append(dict(arm=arm,seed=seed,n=ok.sum(),same=(d["swap"][ok]==d["c"][ok]%2).mean(),
                                site=(d["swap"][ok]==1-d["c"][ok]%2).mean()))
        for group,items in (("first",raw[:8]),("repeat",raw[8:]),("all",raw)):
            d={k:np.concatenate([v[k] for v in items]) for k in items[0]}
            ok=d["ok"]
            n=len(ok)
            actions.append(dict(arm=arm,group=group,n=n,eligible=ok.sum(),repeat=(d["top"]>=2).sum(),
                               **{k:d[k].mean() for k in ("moved","take","drop","push","idle","ramp","water","baskets")}))
            labels=["old","swap"]+([] if arm=="random" else ["short","free0","free1","guide0","guide1"])
            for part,mask in (("all",ok),("held",ok&d["hold"]),("approach",ok&d["approach"])):
                if mask.sum()<2:continue
                color=d["c"][mask]%2
                base=dict(arm=arm,group=group,part=part,n=mask.sum())
                # Exact expected agreement under within-stratum permutations of inferred color.
                s=d["stratum"][mask]
                f=np.bincount(s,weights=color)[s]/np.bincount(s)[s]
                scores={}
                for label in labels:
                    dest=d[label][mask]
                    same=dest==color
                    other=dest==(1-color)
                    scores[label]=same.astype(float)-other
                    expected=np.where(dest<0,0,np.where(dest==1,f,1-f))
                    records.append(dict(**base,test=label,follow=same.mean(),opposite=other.mean(),missing=(dest<0).mean(),
                                         shuffled=expected.mean(),closer=d["closer"][mask].mean(),**interval(scores[label])))
                for title,k,v in (("natural","old","swap"),("center","free0","free1"),("given","guide0","guide1")):
                    if k not in scores:continue
                    for effect,sign in (("color",1),("place",-1)):
                        effects.append(dict(**base,test=title,effect=effect,**interval((scores[k]+sign*scores[v])/2)))
    for name,data in (("actions",actions),("outcome",records),("paired",effects),("batches",batches)):
        write(name,data)


if __name__=="__main__":
    main()
