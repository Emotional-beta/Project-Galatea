"""Isolate properties of a learned predictor using copies, never training on test responses."""
from copy import deepcopy
from orchard import *

DELAY=(0,8,16,32,64,128,256)
RATE=(.03,.06,.12,.24)
HELD=tuple(range(12401,12409))


def fit(z,first,seq,both=True):
    live=np.ones(len(first),bool)
    for ok in seq.T:
        z.see(first,ok,live)
        if both:
            z.see(1-first,~ok,live)


def test(z,f,n_good=6,n_fail=1,repair=0,learn=True,other=None,beta=5):
    z=deepcopy(z)
    z.fresh()
    live=np.ones(len(f),bool)
    def give(t,ok):
        z.see(t,np.full(len(f),ok),live,learn)
    if other is not None:
        for val in other:
            give(1-f,val)
    for _ in range(n_good):
        give(f,True)
    p=[]
    for drop in (False,True):
        y=deepcopy(z)
        for _ in range(n_fail):
            y.see(f,live&~np.full(len(f),drop),live,learn)
        for _ in range(repair):
            y.see(f,live,live,learn)
        p.append(y.policy(f,beta=beta))
    return np.stack(p,1)


def probe(seed):
    old=seed in SEEDS
    if old:
        with np.load(OUT/f"orchard-{seed}.npz") as d:
            f=d["new_color"]
            first=d["old"]
            take=d["eligible"]
            seq=np.stack([d[k+"_history"] for k in JUVENILE])
    else:
        # Independent mechanism probes, no body/survival counts.
        f=stream(seed,40).integers(2,size=N)
        first=stream(seed,55).integers(2,size=N)
        take=np.ones(N,bool)
        seq=calendar(seed,loose=True)
    background=stream(seed,65).random((N,max(DELAY)))<52/64
    counter=stream(seed,67).integers(2,size=N)
    out=dict(ids=np.flatnonzero(take),first=first[take],new=f[take])
    for j,label in enumerate(JUVENILE):
        def put(key,val):
            out[label+"_"+key]=val[take]
        z=Reader(seed)
        fit(z,first,seq[j])
        base=test(z,f)
        put("base",base)
        if old:
            with np.load(OUT/f"orchard-{seed}.npz") as d:
                for ii,mode in enumerate(("normal","once")):
                    np.testing.assert_allclose(base[take,ii],d[f"{label}_{mode}_p"])
        # Test a new item with and without training while it is sampled.
        put("fixed_weights",test(z,f,learn=False))
        put("separate",test(Reader(seed),f))
        put("other_tried",test(z,f,other=[True,False,False,True]))
        put("no_item_trace",test(z,f,n_good=0))
        for k in (1,2,3,4,5,6):
            put(f"miss{k}",test(z,f,n_fail=k))
        for k in (1,2,3,4,5,8,16):
            put(f"return{k}",test(z,f,repair=k))
        for k in (2,8,16,32,64):
            put(f"safe{k}",test(z,f,n_good=k))
        for k in (2,10):
            put(f"beta{k}",test(z,f,beta=k))
        put("relabel",test(z,1-f))
        np.testing.assert_allclose(base,test(z,1-f))
        # Reversing later exposure and presenting exactly identical intermediate experience.
        for kind,source in (("own",seq[j]),("opposite",seq[1-j])):
            zz=deepcopy(z)
            zz.fresh()
            fit(zz,counter,source)
            put(kind,test(zz,f))
        zz=deepcopy(z)
        zz.fresh()
        last=0
        for end in DELAY:
            fit(zz,counter,background[:,last:end])
            put(f"common{end}",test(zz,f))
            last=end
        for rate in RATE:
            zz=Reader(seed,rate=rate)
            fit(zz,first,seq[j])
            put("rate"+str(rate),test(zz,f))
        # Single fruit and equal totals in a canonical random order.
        zz=Reader(seed)
        fit(zz,first,seq[j],both=False)
        put("single_stream",test(zz,f))
        zz=Reader(seed)
        neutral=stream(seed,82).permuted(np.sort(seq[j],axis=1),axis=1)
        fit(zz,first,neutral)
        put("shuffled",test(zz,f))
        # Blind actor with the same retained item-specific estimates as in 001-C.
        half=Reader(seed)
        half.fresh()
        fit(half,f,np.ones((N,6),bool),both=False)
        vals=[]
        for good in (True,False):
            h=deepcopy(half)
            fit(h,f,np.full((N,1),good),both=False)
            vals.append(h.policy(f,half=True))
        put("half",np.stack(vals,1))
    for k in ("separate","shuffled","half"):
        np.testing.assert_array_equal(out["scattered_"+k],out["runs_"+k])
    np.savez_compressed(OUT/f"probe-{seed}.npz",**out)
    print(seed,take.sum(),flush=True)


if __name__=="__main__":
    for s in map(int,sys.argv[1:] or SEEDS+HELD):
        probe(s)

