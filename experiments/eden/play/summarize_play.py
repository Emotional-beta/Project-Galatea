"""Paired per-person endpoints. Serial choices are never independent samples."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from playroom import SEEDS, SETS, BEFORE, AFTER, WINDOW, OUT, FORKS, MODES, COMPLEX, RANDOM, REST

TOYS=("simple","complex","random","rest")
OBS=("numbered","inverse","frozen")+MODES
COLUMNS=("simple","complex","random","rest","gap","rejoin","switch","stay","return_complex","start_complex","start_random")
PARTS=("early","late","hour")
DIFFS=("early_gap","late_gap","hour_gap","complex_early_minus_late","early_simple_gap",
       "new_minus_same","new_minus_coin","new_minus_same_late","new_minus_coin_late",
       "new_minus_same_return","new_minus_coin_return","swap_now_complex_minus_random",
       "new_minus_same_next","new_minus_coin_next","new_minus_same_last_clock",
       "complex_early_minus_late_conditional")


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def difference(x):
    x=np.asarray(x,float)*100
    avg=x.mean()
    d=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(pp=avg,lo=avg-d,hi=avg+d,positive=(x>0).mean(),equal=(x==0).mean())


def activity(a):
    prev=a[:,:-1]
    now=a[:,1:]
    relaunch=(prev==REST)&(now!=REST)
    change=(prev!=REST)&(now!=REST)&(now!=prev)
    repeat=(prev!=REST)&(now==prev)
    seen=np.cumsum(prev==COMPLEX,axis=1)>0
    back=(prev!=COMPLEX)&(now==COMPLEX)&seen
    fields=[(a==j).mean(1) for j in range(4)]
    fields.extend([fields[1]-fields[2],relaunch.mean(1),change.mean(1),repeat.mean(1),back.mean(1),
                   (relaunch&(now==COMPLEX)).mean(1),(relaunch&(now==RANDOM)).mean(1)])
    return np.stack(fields,1)


def windows(actions):
    # Windows start AFTER first touching the original complex shell. Keep unobserved people.
    n=len(actions)
    contacts=actions==COMPLEX
    first=np.where(contacts.any(1),contacts.argmax(1),AFTER)
    t=first[:,None]+np.arange(1,241)
    valid=t<AFTER
    hit=contacts[np.arange(n)[:,None],np.minimum(t,AFTER-1)]&valid
    leave=np.maximum.accumulate(valid&~hit,axis=1)
    back=hit&leave
    return np.stack([first<AFTER,first,hit[:,0],hit[:,:120].mean(1),hit[:,120:].mean(1),
                     back[:,:120].any(1),back[:,:120].mean(1),valid[:,:120].all(1),
                     (actions[:,-120:]==COMPLEX).mean(1),(actions[:,-120:]==RANDOM).mean(1)],1)


def summarize_case(z,mode):
    log=z[mode]
    acts=log[:,:,0]
    pre=np.stack([activity(a) for a in (acts[:,:240],acts[:,480:],acts)],1)
    scores=[]
    for i in range(6):
        d=log[:,120*i:120*(i+1)]
        want=d[:,:,3]
        pred=d[:,:,4]
        correct=np.where(pred==125,.5,want==(pred>125))
        rows=[]
        for j in range(4):
            mask=d[:,:,0]==j
            rows.append(np.stack([mask.sum(1),(mask*correct).sum(1),(((pred/250.-want)**2)*mask).sum(1)],1))
        scores.append(np.stack(rows,1))
    forks=[]
    follow=[]
    checks=[]
    for fork in FORKS:
        a=z[mode+"_"+fork][:,:,0]
        forks.append(windows(a))
        follow.append(np.stack([np.stack([(w==k).mean(1) for k in range(4)],1) for w in np.split(a,3,axis=1)],1))
        checks.append(z[mode+"_"+fork+"_probe"])
    forks=np.stack(forks,1)
    old,new,coin,swap=forks.transpose(1,0,2)
    for f in (new,coin):
        np.testing.assert_array_equal(old[:,:2],f[:,:2])
    e,l,h=pre.transpose(1,0,2)
    cond=lambda p: p[:,1]/np.maximum(1-p[:,3],1e-9)
    gap=np.stack([e[:,4],l[:,4],h[:,4],e[:,1]-l[:,1],e[:,0]-e[:,2],
                  new[:,3]-old[:,3],new[:,3]-coin[:,3],new[:,4]-old[:,4],new[:,4]-coin[:,4],
                  new[:,6]-old[:,6],new[:,6]-coin[:,6],swap[:,9]-swap[:,8],
                  new[:,2]-old[:,2],new[:,2]-coin[:,2],new[:,8]-old[:,8],cond(e)-cond(l)],1)
    return dict(pre=pre,forks=forks,diff=gap,scores=np.stack(scores,1),follow=np.stack(follow,1),
                probe=z[mode+"_probe"],checks=np.stack(checks,1))


def one(seed):
    out={}
    for source in (0,1):
        for name,keys in (("number",("shared","reverse","frozen")),("play",MODES)):
            with np.load(OUT/f"{name}-{source}-{seed}.npz") as z:
                for k in keys:
                    label={"shared":"numbered","reverse":"inverse"}.get(k,k) if name=="number" else k
                    out[source,label]=summarize_case(z,k)
    return out


def main():
    with ProcessPoolExecutor(5) as pool:
        raw=dict(zip(SEEDS,pool.map(one,SEEDS)))
    times,changes,tests,curves,posts,batches=[],[],[],[],[],[]
    for source in (0,1):
        for mode in OBS:
            cases={s:raw[s][source,mode] for s in SEEDS}
            for seed,b in cases.items():
                batches.append(dict(source=source,mode=mode,seed=seed,n=len(b["pre"]),
                                    **dict(zip(DIFFS,100*b["diff"].mean(0)))))
            for label,seeds in {**SETS,"all":SEEDS}.items():
                d={k:np.concatenate([cases[s][k] for s in seeds]) for k in cases[seeds[0]]}
                n=len(d["pre"])
                basis=dict(source=source,mode=mode,cohort=label,n=n)
                for name,x in zip(PARTS,d["pre"].mean(0)):
                    times.append(dict(**basis,part=name,**dict(zip(COLUMNS,x))))
                for metric,x in zip(DIFFS,d["diff"].T):
                    tests.append(dict(**basis,metric=metric,**difference(x)))
                for k,fork in enumerate(FORKS):
                    x=d["forks"][:,k].mean(0)
                    changes.append(dict(**basis,fork=fork,touch=x[0],wait=x[1],next=x[2],first120=x[3],
                                        later120=x[4],revisit=x[5],back_share=x[6],full=x[7],late_original=x[8],late_other=x[9]))
                    for j,p in enumerate(d["follow"][:,k].mean(0)):
                        test=d["checks"][:,k,j].astype(float).mean(0)
                        posts.append(dict(**basis,fork=fork,end=(j+1)*WINDOW,**dict(zip(TOYS,p)),
                            probe_original=test[1,0],probe_other=test[2,0],loss_original=test[1,1]))
                probes=d["probe"].astype(float).mean(0)
                for i,w in enumerate(d["scores"].sum(0)):
                    assert w[:,0].sum()==n*WINDOW
                    row=dict(**basis,end=(i+1)*WINDOW)
                    for j,key in enumerate(TOYS):
                        count,correct,loss=w[j]
                        row[key]=count/(n*WINDOW)
                        if j!=REST:
                            row[key+"_hit"]=correct/count
                            row[key+"_loss"]=loss/count
                            row[key+"_probe"]=probes[i,j,0]
                            row[key+"_brier"]=probes[i,j,1]
                    curves.append(row)
    for name,rows in (("time",times),("forks",changes),("differences",tests),("curves",curves),
                      ("batches",batches),("post",posts)):
        write(name,rows)


if __name__=="__main__":
    main()
