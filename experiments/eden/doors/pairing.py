"""Within-life replay. The data generator alone knows which schedules were paired."""
import numpy as np
from cohort import rng

LINKS=("same","random","opposite")
STAGES=16


def schedules(random,n,k=STAGES):
    """Independent offsets; each 16-round block has three misses, last position shared."""
    stop=random.integers(8,13,(n,k,4))
    stop[:,:,-1]=7
    # Pick two nonadjacent offsets in [1, stop-2] by sampling without replacement.
    ranks=random.random((n,k,4,9))
    ranks[np.arange(9)>=stop[...,None]-3]=2.
    a,b=np.sort(np.argsort(ranks,axis=-1)[...,:2],axis=-1).transpose(3,0,1,2)
    scatter=np.stack((1+a,2+b,stop),axis=-1)
    runs=stop[...,None]+np.arange(-2,1)
    x=np.ones((n,k,4,16),bool)
    burst=random.permuted(np.broadcast_to([False,False,True,True],(n,k//4,4)),axis=2).reshape(n,k)
    pos=np.where(burst[...,None,None],runs,scatter)
    np.put_along_axis(x,pos,False,axis=3)
    return x.reshape(n,k,64),burst


def practice(seed,n):
    """Within each quartet of scenes, permute whole records incl. all door events."""
    source=rng(seed,5)
    fruit,ft=schedules(source,n)
    door,dt=schedules(source,n)
    order=np.argsort(dt.reshape(n,-1,4),axis=2,kind="stable")
    rank=np.argsort(np.argsort(ft.reshape(n,-1,4),axis=2,kind="stable"),axis=2)
    out={}
    for label,key in zip(LINKS,(rank,rank%2*2+rank//2,rank^2)):
        idx=np.take_along_axis(order,key,axis=2)+4*np.arange(STAGES//4)[None,:,None]
        out[label]=np.take_along_axis(door,idx.reshape(n,-1,1),axis=1)
    return fruit,out


def observe(seed,n):
    """Practice uses matched maintenance. Only changes in energy and door motion are recorded."""
    food,doors=practice(seed,n)
    # In 001-D one paired meal lasts 10 s, sugar arrives at seconds 5 and 10.
    start=np.full(food.shape,64,np.int16)
    at5=start-5+10*food
    at10=at5-5+10*(~food)
    assert (start==at10).all()
    return at5>start-4,doors
