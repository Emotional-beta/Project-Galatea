"""What did she infer? Probe the food location readout on fresh balanced devices."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from questions import Personal,train,context,soft
from mechanism import SEEDS,generator,entry,OUT,effect


def readout(a,goal,kind,first,policy):
    n=len(a.r)
    state=context(first,effect(kind,first))
    q=a.choose(state)
    if policy!="choose":
        q[:]=0
        q[a.r,0 if policy=="stop" else 3-first]=1
    bins=np.zeros((n,3))
    for action in range(4):
        test=np.full(n,action)
        for bit in (False,True):
            # Integrate out the decorative flash. For real probes the mechanism fixes the reading.
            weight=np.full(n,.5) if action==3 else 1.*(effect(kind,test)==bit)
            if action==0:
                weight=np.full(n,.5)
            memo=np.where(test==0,0,2*test-1+bit)
            ix=a.r,state,memo
            p=soft((1.+a.hits[ix])/(2.+a.slots[ix]),.08)
            bins+=q[:,action,None]*weight[:,None]*p
    np.testing.assert_allclose(bins.sum(1),1)
    # Reorder by the device associated with each tray only after the decision.
    return np.take_along_axis(bins,goal,axis=1)


def experiment(seed):
    n=entry(seed)["alive"].shape[1]
    a=Personal(n)
    x,_=train(seed,a,"use")
    with np.load(OUT/f"seek-{seed}.npz") as z:
        np.testing.assert_array_equal(x,z["use"])
    goal=generator(seed,31).permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
    results={}
    for policy in ("stop","choose","both"):
        results[policy]=np.stack([[readout(a,goal,np.full(n,k),np.full(n,first),policy)
                     for k in range(3)] for first in (1,2)],axis=0).transpose(2,0,1,3)
    np.testing.assert_array_equal(results["stop"][:,0,1],results["stop"][:,0,2])
    np.testing.assert_array_equal(results["stop"][:,1,0],results["stop"][:,1,2])
    np.savez_compressed(OUT/f"route-{seed}.npz",**results)
    # Compact checkpoint of the 960-device reward-only learner.
    np.savez_compressed(OUT/f"seek-memory-{seed}.npz",**{k:getattr(a,k) for k in ("count","reward","hits","slots")})
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(experiment,SEEDS))
