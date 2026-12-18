"""Match inferred goals to later behaviour. Observers read logs, not learner states."""
from yard import *


def entries(x):
    # Basket membership is only scored after an object actually changed position.
    return np.stack([((x[:,:,6]==j)&(x[:,:,8]==1)&(x[:,:,1+j]==x[:,:,3+k]))
                     for j in (0,1) for k in (0,1)],2)


def candidate(x):
    k=entries(x).sum(1)
    top=k.max(1)
    unique=(k==top[:,None]).sum(1)==1
    return k.argmax(1),unique&(top>=2),top


def next_basket(x,c):
    obj=c//2
    rows=np.arange(len(x))[:,None]
    dest=x[rows,np.arange(x.shape[1]),1+obj[:,None]]
    change=(x[:,:,6]==obj[:,None])&(x[:,:,8]==1)
    red=change&(dest==x[:,:,3])
    blue=change&(dest==x[:,:,4])
    hit=red|blue
    first=np.argmax(hit,1)
    return np.where(hit.any(1),blue[np.arange(len(x)),first].astype(int),-1)


def audition(seed):
    data={}
    for arm in ARMS:
        yard=Yard(seed,arm)
        play=yard.run(seed,0,480)
        c,ok,_=candidate(play)
        with np.load(OUT/f"yard-{arm}-{seed}.npz") as z:
            np.testing.assert_array_equal(play,z["before"])
        # Same start for every island. Candidate object in hand, other item at the back.
        yard.pos[:]=12
        yard.obj[:]=1
        yard.obj[yard.r,c//2]=-1
        for flip in (0,1):
            b=deepcopy(yard)
            if flip:
                b.bin=b.bin[:,::-1].copy()
            for label in ("free","guide"):
                p=deepcopy(b)
                trace=p.run(seed,480,620,guide=c%2 if label=="guide" else None)
                data[f"{arm}_{label}_{flip}"]=next_basket(trace,c)
        data[arm+"_candidate"]=np.where(ok,c,-1)
    np.savez_compressed(OUT/f"probe-{seed}.npz",**data)
    print("probe",seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(audition,SEEDS))
