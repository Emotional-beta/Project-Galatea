"""Fresh, longer challenge. Can past prediction errors select a useful model?"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from island import Start,REPEAT,OUT,World,observe
from rhythm import pool,play


def stream(seed,n):
    # The tree, environment signals and noise continue without restarting at boundaries.
    w=World(seed+481000,n,"stable",2048)
    misc=np.random.default_rng([508,seed])
    x=w.senses
    times=np.arange(len(x))[:,None]
    steps=np.arange(1,6)[:,None]*340+misc.integers(-90,91,(5,n))
    block=np.sum(times[None,:,:]>=steps[:,None,:],axis=0)
    jitter=(block+misc.integers(0,2,n))%2==1
    cols=np.arange(n)[None,:]
    signals=np.argsort(misc.random((n,6)),axis=1)
    delay=misc.integers(3,16,(n,6))
    sign=misc.integers(0,2,(n,6))*2-1
    variable=misc.integers(-1,2,block.shape)*jitter
    origin=times-delay[cols,block]-variable
    # Unobserved pre-start has no effects on observations after t=15.
    initial=misc.choice([-1,1],size=(16,n,6)).astype(np.int8)
    signal=np.concatenate((initial,x[:,:,:6]),axis=0)
    y=signal[origin+16,cols,signals[cols,block]]*sign[cols,block]
    x[:,:,6]=y*np.where(misc.random(block.shape)<.03,-1,1)
    return w,jitter


def select(fast,broad,visible):
    """Squared prediction losses are settled only when the future reading arrives."""
    gain=np.zeros(fast.shape[1])
    chosen=fast.copy()
    share=fast.copy()
    for t in range(len(fast)):
        if t>=2:
            actual=visible[t]>0
            gain=.97*gain+(actual-fast[t-2])**2-(actual-broad[t-2])**2
        share[t]=1/(1+np.exp(-4*gain))
        chosen[t]=(1-share[t])*fast[t]+share[t]*broad[t]
    return chosen,share


def trial(seed):
    b=Start(seed)
    w,jitter=stream(seed,b.n)
    p=observe(w.senses,targets=(6,))["p"][:,:,0]
    q=pool(w.senses)
    combined,share=select(p,q,w.senses[:,:,6])
    data={}
    for name,h in (("fast",p),("broad",q),("learn",combined)):
        actual=w.senses[2:,:,6]>0
        ok=(h[:-2]>.5)==actual
        hit=np.where(h[:-2]==.5,.5,ok)
        data[name+"_loss"]=((actual-h[:-2])**2).mean(0)
        data[name+"_acc"]=hit.mean(0)
        for steady,regime in ((True,"fixed"),(False,"variable")):
            mask=jitter[2:]!=steady
            data[name+"_"+regime]=(hit*mask).sum(0)/mask.sum(0)
            data["share_"+regime]=(share[:-2]*mask).sum(0)/mask.sum(0)
        # Common action rule, to isolate the influence of the predictions.
        for wait in (3,8):
            data[name+"_"+str(wait)]=np.stack([play(b,w,a,h,wait,True) for a in (0,1)])
    np.savez_compressed(OUT/f"mixed-{seed}.npz",**data)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(trial,REPEAT))
