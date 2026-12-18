"""Follow-up prompted by the cost of repeated attempts at an always shut gate."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from cohort import Start,OUT,ORIGINAL,REPEAT,rng
from pairing import observe
from door_task import trial,ENDS,make,probability
from room import Room

EXTRA=("rotate","shut","mixed","short","erased","begin","middle","shuffle","early3")


def curriculum(seed,n,version):
    fruit,gates=observe(seed,n)
    gates=gates["same"].copy()
    if version in ("rotate","mixed"):
        r=rng(seed,78)
        shifted=(np.arange(64)+r.integers(64,size=(n,16,1)))%64
        gates=np.take_along_axis(gates,shifted,axis=2)
    if version in ("shut","mixed"):
        # First quartet includes two scattered and two clustered orchard sequences.
        gates[:,:4]=False
    if version in ("begin","middle","shuffle","early3"):
        # Exactly twelve misses per practice door, including the four modified doors.
        first=gates[:,:4]
        if version=="shuffle":
            first[:]=rng(seed,80).permuted(first,axis=2)
        elif version=="early3":
            first[:]=np.arange(64)%16>=3
        else:
            offset=0 if version=="begin" else 26
            first[:]=True
            first[:,:,offset:offset+12]=False
        assert (gates.sum(2)==52).all()
    if version=="short":
        return fruit[:,:4],gates[:,:4]
    if version=="erased":
        fruit=rng(seed,79).permuted(fruit,axis=2)
    return fruit,gates


def probe(z,n):
    a=np.zeros(n,int)
    y=np.ones(n,bool)
    for k in range(7):
        z.see(a,y if k<6 else ~y,y)
    reports=[]
    for _ in range(6):
        reports.append(z.values())
        z.see(1-a,~y,y)
    return np.stack(reports,1)


def job(args):
    from learn import fit,initial,Association
    seed,version=args
    b=Start(seed)
    if version=="same":
        models=[make(b,version,a) for a in (0,1)]
    else:
        params=fit(initial(seed,b.n),*curriculum(seed,b.n,version))
        if version=="middle":
            np.savez_compressed(OUT/f"memory-{seed}-middle-16.npz",*params)
        models=[Association(params,seq) for seq in b.fruit]
    p=np.array([probe(deepcopy(z),b.n) for z in models])
    t,f=[],[]
    for z in models:
        for end in ENDS:
            q,log=trial(b,deepcopy(z),end)
            f.append(probability(q))
            t.append(log)
    t=np.array(t).reshape(2,3,b.n,31,4)
    f=np.array(f).reshape(2,3,b.n)
    np.testing.assert_allclose(p[:,:,0,0],.5-np.log((f[:,1]-.1)/(.9-f[:,1]))/5,atol=1e-6)
    np.savez_compressed(OUT/f"cost-{seed}-{version}.npz",forecast=p,choice=f,alive=t[:,:,:,-1,3],
                        first=t[:,:,:,7,0],opened=t[:,:,:,7:,1].sum(3).astype(np.uint8))
    print(seed,version,flush=True)


if __name__=="__main__":
    import sys
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(job,[(s,v) for s in ORIGINAL+REPEAT for v in (sys.argv[1:] or ("same",)+EXTRA)]))
