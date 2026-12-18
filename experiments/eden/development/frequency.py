"""Independent predictor experiment. Vary rule-switch count and outcome noise separately."""
import sys
from sensitivity import test,fit,Reader,N,stream,OUT
from results_table import write,double,interval
import numpy as np
BATCHES=tuple(range(12601,12609))


def schedule(seed,runs):
    # Equal occupancy across latent rules. Variable segment lengths, no fixed signal.
    rng=stream(seed,200+runs)
    k=runs//2
    v=np.zeros((N,72),bool)
    for j in range(N):
        widths=np.stack([rng.multinomial(32-2*k,np.full(k,1/k))+2 for _ in range(2)],1)
        v[j,:64]=np.repeat(np.tile([0,1],k),widths.ravel())
    v[:,64:]=True
    assert (v.sum(1)==40).all() and ((v[:,1:]!=v[:,:-1]).sum(1)==runs-1).all()
    return v


def run(seed):
    source=stream(seed,1).integers(2,size=N)
    f=stream(seed,2).integers(2,size=N)
    draw=stream(seed,3).random((N,64))
    d={"first":source,"new":f}
    for label,runs in (("rare",4),("often",16)):
        latent=schedule(seed,runs)
        for noise in (0,4):
            y=latent.copy()
            for state in (True,False):
                columns=np.where(latent[:,:64]==state,draw,2.).argsort(1)[:,:noise]
                y[np.arange(N)[:,None],columns]^=True
            assert (y.sum(1)==40).all() and (y[:,64:]).all()
            assert ((y!=latent).sum(1)==2*noise).all()
            key=f"{label}_{noise}_"
            d[key+"seq"]=y
            z=Reader(seed)
            fit(z,source,y)
            d[key+"choices"]=test(z,f)
            d[key+"scores"]=test(z,f,beta=2)
    np.savez_compressed(OUT/f"frequency-{seed}.npz",**d)
    print(seed,flush=True)


def report():
    d={}
    for seed in BATCHES:
        with np.load(OUT/f"frequency-{seed}.npz") as z:
            for k in z:
                d.setdefault(k,[]).append(z[k])
    d={k:np.concatenate(v) for k,v in d.items()}
    rows=[]
    for label in ("rare","often"):
        for noise in (0,4):
            k=f"{label}_{noise}_"
            y=d[k+"seq"]
            transition=100*((~y[:,1:])&(~y[:,:-1])).sum(1)/32
            p=d[k+"choices"]
            rows.append(dict(changes=3 if label=="rare" else 15,flips=2*noise,
                             stay_bad=transition.mean(),ok=100*p[:,0].mean(),bad=100*p[:,1].mean(),
                             **interval(p[:,1]-p[:,0])))
    contrasts=[]
    for noise in (0,4):
        for key in ("choices","scores"):
            a=np.stack([d[f"{lab}_{noise}_{key}"] for lab in ("rare","often")],1)
            contrasts.append(dict(flips=noise*2,sensitivity=5 if key=="choices" else 2,**double(a)))
    write("frequency",rows)
    write("frequency-differences",contrasts)
    for r in rows+contrasts:
        print(*r.values())


if __name__=="__main__":
    if sys.argv[1:]==["--report"]:
        report()
    else:
        for seed in map(int,sys.argv[1:] or BATCHES):
            run(seed)
        if not sys.argv[1:]:
            report()

