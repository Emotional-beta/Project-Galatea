"""Hold out four fresh playrooms for the same G individuals. Vary bonus weights separately."""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from playroom import OUT, SEEDS, SETS, Player, SOURCES, resume, segment, world, np
from summarize_play import write, difference

WEIGHTS=(5,10,20,40)
NREP=4


def rates(a):
    return np.stack([(a==j).mean(1) for j in range(4)],1)


def collect(seed):
    life=resume(seed,*SOURCES[0])
    n=life.n
    with np.load(OUT/f"number-0-{seed}.npz") as z:
        original=rates(z["shared"][:,:240,0])
    rank=original[:,1]-original[:,2]
    ties=np.random.default_rng([510,seed,11]).random(n)
    top=np.zeros(n,bool)
    top[np.lexsort((ties,-rank))[:round(n*.1)]]=True
    held=[]
    for i in range(NREP):
        env=world(seed,n,20+i)
        p=Player(deepcopy(life),True)
        log,_=segment(p,env,"shared","same",0,240)
        held.append(rates(log[:,:,0]))
    env=world(seed,n,24)
    variants=[]
    for name,c in (("gain",40),("surprise",10)):
        v=[]
        for w in WEIGHTS:
            p=Player(deepcopy(life),True)
            log,_=segment(p,env,name,"same",0,240,strength=w/c)
            v.append(rates(log[:,:,0]))
        variants.append(v)
    np.savez_compressed(OUT/f"replica-{seed}.npz",original=original,top=top,
                        held=np.stack(held,1),variants=np.array(variants).transpose(2,0,1,3))
    print(seed,flush=True)


def summarize():
    groups=[]
    sensitivity=[]
    contrast=[]
    for cohort,seeds in {**SETS,"all":SEEDS}.items():
        cases=[]
        for seed in seeds:
            with np.load(OUT/f"replica-{seed}.npz") as raw:
                cases.append(dict(raw))
        z={k:np.concatenate([c[k] for c in cases]) for k in cases[0]}
        status=z["top"]
        for label,x in (("original",z["original"]),("held",z["held"].mean(1))):
            delta=x[:,1]-x[:,2]
            for group,mask in (("all",np.ones(len(status),bool)),("top",status),("others",~status)):
                groups.append(dict(cohort=cohort,phase=label,group=group,n=int(mask.sum()),
                    complex=x[mask,1].mean(),random=x[mask,2].mean(),**difference(delta[mask])))
            t=delta[status]*100
            b=delta[~status]*100
            m=t.mean()-b.mean()
            d=1.96*np.sqrt(t.var(ddof=1)/len(t)+b.var(ddof=1)/len(b))
            contrast.append(dict(cohort=cohort,phase=label,n=len(t)+len(b),pp=m,lo=m-d,hi=m+d))
        for mode,values in zip(("gain","surprise"),z["variants"].transpose(1,2,0,3)):
            for w,x in zip(WEIGHTS,values):
                a,b,c,d=x.mean(0)
                sensitivity.append(dict(cohort=cohort,mode=mode,weight=w,n=len(x),simple=a,complex=b,
                                         random=c,rest=d,**difference(x[:,1]-x[:,2])))
    write("individuals",groups)
    write("individual_contrast",contrast)
    write("sensitivity",sensitivity)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(collect,SEEDS))
    summarize()
