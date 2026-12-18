"""Vary how many rounds a rule lasts, paired with identical food timing in each case."""
from grow import (np,SEEDS,SETS,N,STEPS,PERIOD,OUT,deepcopy,train,newborn,
                  load_parameters,ProcessPoolExecutor,h)
from free_play import TOY_SEED,LENGTH
from i_stats import write,ci,activity

PERIODS=(80,160,320,480,960)


def measure(code,picks):
    hit=((code>>3)&1).reshape(len(code),-1,80)
    quick=((code>>4)&1).mean(1)
    early=activity(picks[:,:240])
    late=activity(picks[:,-240:])
    return np.stack([hit.mean((1,2)),quick,early[:,4],early[:,5],late[:,4],late[:,5],late[:,7]],1)


def run(seed):
    born=newborn(seed)
    first=h.world(seed,N,TOY_SEED)
    out={}
    for period in PERIODS[1:-1]:
        pair=[]
        meal=None
        for j in range(2):
            a=train(deepcopy(born),seed,True,meal,period=period)
            if j==0:
                meal=((a["code"]>>4)&1).astype(bool)
            else:
                np.testing.assert_array_equal(meal,(a["code"]>>4)&1)
            p=load_parameters(deepcopy(born),"x",{"x_"+k:v for k,v in a.items()})
            log,_=h.segment(p,first,"shared","same",0,LENGTH)
            pair.append(measure(a["code"],log[:,:,0]))
        out[str(period)]=np.stack(pair,1)
    with np.load(OUT/f"child-{seed}.npz") as c,np.load(OUT/f"play-{seed}.npz") as f:
        for period,names in ((PERIOD,("change","shadow")),(STEPS,("stable","replay"))):
            out[str(period)]=np.stack([measure(c[k+"_code"],f[k+"_first"]) for k in names],1)
    np.savez_compressed(OUT/f"pace-{seed}.npz",**out)
    print("pace",seed,flush=True)


def report():
    rows=[]
    for cohort,seeds in {**SETS,"all":SEEDS}.items():
        for period in PERIODS:
            parts=[]
            for seed in seeds:
                with np.load(OUT/f"pace-{seed}.npz") as z:
                    parts.append(z[str(period)])
            paired=np.concatenate(parts)
            for j,k in enumerate(("correct","early_meal","early_simple","early_random","late_simple","late_random","late_stay")):
                a,b=paired[:,:,j].T
                rows.append(dict(cohort=cohort,n=len(a),period=period,switches=STEPS//period-1,metric=k,
                                 active=a.mean(),replay=b.mean(),**ci(a-b)))
    write("pace",rows)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,SEEDS))
    report()
