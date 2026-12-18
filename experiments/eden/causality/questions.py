"""Reward-only search on single-use devices. No world label enters the policy."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from mechanism import SEEDS,OUT,entry,generator,effect

NROUND=960
REGIMES=("use","locked","sham","bonus")
COSTS=(0.,.5,1.,2.,4.)
STEPS=(0,48,240,480,NROUND)
TRANSFER=(0,16,64,240,480,NROUND)


def soft(q,temp,lapse=.08):
    x=np.exp((q-q.max(axis=-1,keepdims=True))/temp)
    return lapse/q.shape[-1]+(1-lapse)*x/x.sum(-1,keepdims=True)


def sample(p,u):
    return (u[:,None]>np.cumsum(p[:,:-1],axis=1)).sum(1)


def context(first,answer):
    return (first-1)*2+answer.astype(int)


class Personal:
    def __init__(self,n):
        self.r=np.arange(n)
        # Store personal success and attempt counts. Optimism is identical across actions.
        self.count=np.zeros((n,4,4))
        self.reward=np.zeros_like(self.count)
        self.slots=np.zeros((n,4,7,3))
        self.hits=np.zeros_like(self.slots)

    def choose(self,state,cost=1.):
        rows=(self.r,state)
        value=(1.+self.reward[rows])/(2.+self.count[rows])
        price=np.array([0.,cost,cost,cost])
        return soft(10*value-price,.48)

    def forage(self,state,memory,u):
        ix=self.r,state,memory
        score=(1.+self.hits[ix])/(2.+self.slots[ix])
        return sample(soft(score,.08),u)

    def learn(self,state,query,memory,slot,ate,bonus):
        ix=self.r,state,memory,slot
        self.slots[ix]+=1
        self.hits[ix]+=ate
        ix=self.r,state,query
        self.count[ix]+=1
        self.reward[ix]+=ate+bonus/10

    def test(self,cost=1.):
        # Paired end choices, each on a separate terminal device, no subsequent training.
        out=[]
        for first in (1,2):
            for resolved in (0,1):
                p=self.choose((first-1)*2+resolved,cost)
                out.append(p[:,[0,first,3-first,3]])
        return np.stack(out,axis=1) # individual, first action by answer, option


def experience(seed,n,offset=0):
    # Both a personal arbitrary bin mapping and common draws for all comparisons.
    order=generator(seed,31).permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
    r=generator(seed,32+offset)
    for _ in range(NROUND):
        kind=r.integers(3,size=n)
        first=r.integers(1,3,n)
        yield kind,first,order[np.arange(n),kind],*r.random((4,n))


def train(seed,agent,mode,offset=0):
    """The physical switch has no direct food effect on the demonstration apparatus.
    A one-point charge is known before purchase. A single choice can yield 10 points.
    """
    n=len(agent.r)
    snapshots=[]
    end=[]
    locked=mode in ("locked","bonus")
    checkpoints=TRANSFER if offset else STEPS
    for t,(kind,first,goal,u,noise,random_light,k) in enumerate(experience(seed,n,offset)):
        if t in checkpoints:
            snapshots.append(agent.test().astype(np.float32))
        pre=effect(kind,first)
        state=context(first,pre)
        # In locked conditions the final slot is irrevocably selected here.
        blank=np.zeros(n,int)
        if locked:
            slot=agent.forage(state,blank,k)
        query=sample(agent.choose(state),u)
        other=(query==3-first)
        cross=effect(kind,query)
        if mode=="sham":
            # For an ambiguous first result the missing response is replaced by
            # a fresh fair bit. The known/repeated outcomes keep their physical values.
            cross=np.where(other&~pre,noise<.5,cross)
        seen=np.where(query==3,random_light<.5,cross)
        memory=np.where(query==0,0,2*query-1+seen)
        if locked:
            memory=blank
        else:
            slot=agent.forage(state,memory,k)
        ate=slot==goal
        bonus=(other&~pre)*3. if mode=="bonus" else 0.
        agent.learn(state,query,memory,slot,ate,bonus)
        if t>=NROUND-192:
            end.append(np.stack([ate,query>0,~pre,other&~pre,(query==3)&~pre],axis=1))
    snapshots.append(agent.test().astype(np.float32))
    assert len(snapshots)==len(checkpoints)
    return np.stack(snapshots,axis=1),np.sum(end,axis=0,dtype=np.int16)


def run(seed):
    n=entry(seed)["alive"].shape[1]
    result={}
    for regime in REGIMES:
        model=Personal(n)
        path,tail=train(seed,model,regime)
        result[regime]=path
        result[regime+"_tail"]=tail
        result[regime+"_costs"]=np.stack([model.test(c).astype(np.float32) for c in COSTS],axis=1)
        if regime=="use":
            # A deliberate test of habit. Reuse action values without a context flag.
            transfer,tail2=train(seed,deepcopy(model),"locked",offset=1)
            result["habit"]=transfer
            result["habit_tail"]=tail2
    np.savez_compressed(OUT/f"seek-{seed}.npz",**result)
    print(seed,n,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
