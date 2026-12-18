"""Competing cues: which stream does the network use when only one is informative?"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cohort import Start,ORIGINAL,REPEAT,OUT,d,rng
from pairing import schedules,observe
from door_task import probability


def align(series,types):
    """Permute within each four-scenes set to match a target distribution of bursts."""
    n,k,t=series.shape
    is_run=((~series[:,:,1:])&(~series[:,:,:-1])).any(-1)
    order=np.argsort(is_run.reshape(n,-1,4),axis=-1,kind="stable")
    ranks=np.argsort(np.argsort(types.reshape(n,-1,4),axis=-1,kind="stable"),axis=-1)
    idx=np.take_along_axis(order,ranks,axis=2)+4*np.arange(k//4)[None,:,None]
    return np.take_along_axis(series,idx.reshape(n,k,1),axis=1)


def data(seed,n):
    fruit,gates=observe(seed,n)
    # The unrelated door schedule from the original permutation supplies labels only
    # to the world builder, to ensure all four combinations of the two cues occur.
    r=gates["random"]
    light=align(schedules(rng(seed,81),n)[0],((~r[:,:,1:])&(~r[:,:,:-1])).any(-1))
    assert np.array_equal(((~light[:,:,1:])&(~light[:,:,:-1])).any(-1),
                          ((~r[:,:,1:])&(~r[:,:,:-1])).any(-1))
    return np.stack((fruit,light),axis=2),[gates["same"],r]


def job(seed):
    from learn import fit,initial,Association
    b=Start(seed)
    n=b.n
    cues,doors=data(seed,n)
    test_light=d.calendar(seed+6000,n,loose=seed in REPEAT)
    out=np.empty((2,2,2,2,n))
    a=np.zeros(n,int)
    live=np.ones(n,bool)
    for link,gate in enumerate(doors):
        weights=fit(initial(seed,n,2),cues,gate)
        for i,j,miss in np.ndindex(2,2,2):
            z=Association(weights,np.stack((b.fruit[i],test_light[j]),axis=1))
            for t in range(7):
                z.see(a,live if t<6 or not miss else ~live,live)
            out[link,i,j,miss]=probability(z.values())
    np.savez_compressed(OUT/f"cues-{seed}.npz",p=out)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(job,ORIGINAL+REPEAT))
