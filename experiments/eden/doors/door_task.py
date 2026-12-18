"""Paired door decisions. Run each schedule once, reusing data only within an island."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import argparse
import numpy as np
from cohort import Start, ORIGINAL, REPEAT, OUT, d
from pairing import LINKS,observe
from room import Room

GROUPS=("split","tied","cold")+LINKS
ENDS=("normal","once","reverse")


def training(seed,link,stages=16):
    from learn import fit,initial
    n=Start(seed).n
    food,doors=observe(seed,n)
    weights=fit(initial(seed,n),food[:,:stages],doors[link][:,:stages])
    np.savez_compressed(OUT/f"memory-{seed}-{link}-{stages}.npz",*weights)
    print(seed,link,stages,flush=True)
    return weights


def fetch(seed,link,stages=16):
    path=OUT/f"memory-{seed}-{link}-{stages}.npz"
    if not path.exists():
        if link=="middle":
            raise FileNotFoundError("Run python followup.py middle first")
        return training(seed,link,stages)
    with np.load(path) as data:
        return [data[k] for k in data.files]


def make(batch,group,arm,stages=16):
    if group in ("split","tied"):
        return batch.reader(arm,group=="tied")
    from learn import Association,initial
    weights=initial(batch.seed,batch.n) if group=="cold" else fetch(batch.seed,group,stages)
    return Association(weights,batch.fruit[arm])


def probability(values):
    return .1+.8*d.sigmoid(5*(values[:,1]-values[:,0]))


def trial(batch,model,end,forced=7,draws=None):
    room=Room(batch.seed,batch.energy)
    track=[]
    if draws is None:
        draws=batch.draws
    for t in range(7+len(draws)):
        if t==7:
            forecast=model.values()
        if t<forced:
            alt=np.zeros(batch.n,bool)
        else:
            alt=draws[t-7]<probability(model.values())
        if t<6 or end=="normal":
            ok=~alt
        elif t==6:
            ok=np.zeros(batch.n,bool)
        else:
            ok=alt if end=="reverse" else ~alt
        alt=alt & room.alive
        success=room.step(alt,ok)
        model.see(alt.astype(int),success,room.alive)
        track.append(np.stack((alt,success,room.energy,room.alive),1).astype(np.uint8))
    return forecast,np.stack(track,1)


def run(seed,group):
    b=Start(seed)
    models=[make(b,group,a) for a in (0,1)]
    f,t=zip(*[trial(b,deepcopy(m),end) for m in models for end in ENDS])
    f=np.array(f).reshape(2,3,b.n,2)
    t=np.array(t).reshape(2,3,b.n,31,4)
    np.testing.assert_array_equal(f[:,1],f[:,2])
    np.testing.assert_array_equal(t[:,1,:,:7],t[:,2,:,:7])
    np.testing.assert_array_equal(t[:,1,:,7,0],t[:,2,:,7,0])
    np.testing.assert_array_equal(t[0,:,:,:7],t[1,:,:,:7])
    assert t[:,:,:,:8,3].all()
    assert t[:,:,:,:6,1].all() and not t[:,1:,:,6,1].any()
    if group=="split":
        np.testing.assert_array_equal(t[0],t[1])
    if group=="tied" and seed in ORIGINAL:
        with np.load(d.OUT/f"orchard-{seed}.npz") as z:
            for a,g in enumerate(d.JUVENILE):
                for i,m in enumerate(("normal","once")):
                    np.testing.assert_allclose(probability(f[a,i]),z[g+"_"+m+"_p"],atol=1e-12)
    np.savez_compressed(OUT/f"doors-{seed}-{group}.npz",forecast=f[:,:2],track=t)
    print(seed,group,"done",flush=True)


def job(args):
    seed,group,retrain=args
    if retrain and group in LINKS:
        training(seed,group)
    run(seed,group)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--retrain",action="store_true")
    p.add_argument("--groups",nargs="+",default=GROUPS,choices=GROUPS+("middle",))
    p.add_argument("--seeds",nargs="+",type=int,default=ORIGINAL+REPEAT)
    args=p.parse_args()
    if args.retrain and "middle" in args.groups:
        p.error("Use python followup.py middle for the additional curriculum")
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(job,[(s,g,args.retrain) for s in args.seeds for g in args.groups]))
