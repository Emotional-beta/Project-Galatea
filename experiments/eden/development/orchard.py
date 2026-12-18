"""Paired 001-D feeding task. Each row owns a body, predictor and history."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"adaptation"))
from verify_baseline import initialize
from forecast import Prediction, evaluate

SEEDS=tuple(range(12301,12309))
N=1024
JUVENILE=("scattered","runs")
POLICY=Prediction(retain=.5)


def stream(seed,key):
    return np.random.default_rng([504,seed,key])


def birth(seed,n=N):
    b=initialize(seed,"half",True,n).grow(256)
    e=b.env
    living=e.alive.copy()
    e.mode="fixed"
    for a in (3,4,4,4):
        e.step(np.full(n,a))
    e.fx[:]=e.x
    e.fy[:]=e.y
    assert not e._stomach.any() and (e.hand[e.alive]==-1).all()
    selected=e.energy>=16
    e.alive[:]=selected
    # Non-participants are outside the subsequent task. Their entry data are retained.
    return e,dict(born=np.arange(n),living=living,eligible=selected,
                  initial=e.energy.copy(),old=e.food.copy())


def calendar(seed,n=N,loose=False):
    """True denotes an effective first fruit. The second one has opposite effect."""
    rng=stream(seed,20+int(loose))
    v=np.ones((2,n,64),bool)
    for i in range(n):
        if not loose:
            for j in range(4):
                end=7 if j==3 else int(rng.integers(7,12))
                pair=rng.choice(np.arange(1,end-1),2,replace=False)
                while abs(int(pair[1]-pair[0]))<2:
                    pair=rng.choice(np.arange(1,end-1),2,replace=False)
                v[0,i,16*j+np.r_[pair,end]]=False
                v[1,i,16*j+np.arange(end-2,end+1)]=False
        else:
            # No blocks. Twelve possible misses across 56 rounds, last one shared.
            # Draw the run lengths first, then distribute free gaps.
            sizes=rng.permutation([2,2,3,5])
            for arm,lens in enumerate((np.ones(12,int),sizes)):
                extra=rng.multinomial(44-len(lens),np.ones(len(lens))/len(lens))
                pos=0
                for gap,width in zip(extra+1,lens):
                    pos+=gap
                    v[arm,i,pos:pos+width]=False
                    pos+=width
                assert pos==56
    assert (v.sum(2)==52).all() and v[:,:,-8:].all()
    assert not ((~v[0,:,1:])&(~v[0,:,:-1])).any()
    return v


def sigmoid(z):
    return 1/(1+np.exp(-z.clip(-40,40)))


class Reader:
    """Self-supervised predictor of a rise given previous rises on that item.

    No biases are tied across people. All weights and biases are personal.
    """
    def __init__(self,seed,n=N,width=8,rate=.12):
        rng=stream(seed,30)
        self.r=np.arange(n)
        self.rate=rate
        self.w=rng.normal(0,.35,(n,5,width))
        self.u=rng.normal(0,.22,(n,width))
        self.b=np.zeros(n)
        self.fresh()

    def fresh(self):
        self.hist=np.zeros((len(self.r),2,5))
        self.hist[:,:,-1]=1
        self.counts=np.zeros((len(self.r),2))
        self.hits=np.zeros_like(self.counts)

    def predict(self,x):
        h=np.tanh(np.einsum("nk,nkj->nj",x,self.w))
        return sigmoid(np.einsum("nj,nj->n",h,self.u)+self.b),h

    def see(self,item,outcome,live,learn=True):
        x=self.hist[self.r,item]
        q,h=self.predict(x)
        if learn:
            step=self.rate*(outcome-q)*live
            grad=step[:,None]*(1-h*h)*self.u
            self.u+=step[:,None]*h
            self.w+=x[:,:,None]*grad[:,None,:]
            self.b+=step
        x[live,:3]=x[live,1:4]
        x[live,3]=2*outcome[live].astype(float)-1
        self.hist[self.r,item]=x
        # Diagnostic half-retention comparison, independent of the neural choice.
        self.counts[live]*=.5
        self.hits[live]*=.5
        where=(self.r[live],item[live])
        self.counts[where]+=1
        self.hits[where]+=outcome[live]
        return q

    def values(self):
        return np.stack([self.predict(self.hist[:,j])[0] for j in range(2)],1)

    def half(self):
        return evaluate(self.hits,self.counts,POLICY)[0]

    def policy(self,familiar,half=False,beta=5):
        q=self.half() if half else self.values()
        return .1+.8*sigmoid(beta*(q[self.r,1-familiar]-q[self.r,familiar]))


def bite(e,item,food,seconds=5):
    """Take, swallow, wait three seconds. Observe the last energy change."""
    e.food[:]=food
    wait=np.full(len(item),4)
    before=e.alive.copy()
    e.step(item)
    assert np.array_equal(before,e.picked)
    can_eat=e.alive.copy()
    e.step(np.full_like(item,2))
    assert np.array_equal(e.swallowed,can_eat)
    e.step(wait)
    e.step(wait)
    prev=e.obs()[:,0]
    e.step(wait)
    outcome=e.obs()[:,0]>prev
    sensed=e.alive.copy()
    assert np.array_equal(outcome[sensed],(item==food)[sensed])
    for _ in range(seconds-5):
        e.step(wait)
    return outcome,sensed


def youth(e,z,first,seq):
    """Only measured energy increases are passed to the learner."""
    alive=e.alive.copy()
    start=e.energy.copy()
    for good in seq.T:
        food=np.where(good,first,1-first)
        for item in (first,1-first):
            y,observed=bite(e,item,food)
            z.see(item,y,observed)
        assert np.array_equal(alive,e.alive) and np.array_equal(start,e.energy)


def adult(e,z,f,fail,draws,mode):
    """New fruit labels, identical evidence to date, then voluntary color choice."""
    z.fresh()
    for _ in range(6):
        z.see(f,*bite(e,f,f,10))
    z.see(f,*bite(e,f,1-f if fail else f,5))
    assert (e.energy[e.alive]>=11).all()
    def alternate(p,u):
        return np.where(u<p,1-f,f)
    q=z.values()
    p=z.policy(f)
    r=z.r
    data=dict(p=p,alt=draws[0]<p,seen=q[r,f],new=q[r,1-f],
              half=z.policy(f,half=True),energy=e.energy.copy(),
              scores=q,terminal_food=f.copy())
    good=np.zeros(len(f),int)
    attempts=good.copy()
    first=good.copy()
    food=1-f if mode=="reverse" else f
    for i,u in enumerate(draws):
        item=alternate(z.policy(f),u)
        before=e.alive & (e.energy>1)
        attempts+=before
        good+=before&(item==food)
        first[(first==0)&before&(item==food)]=i+1
        z.see(item,*bite(e,item,food,8))
    return dict(**data,alive=e.alive.copy(),good=good,attempts=attempts,first=first,
                energy_end=e.energy.copy())


def run(seed):
    base,d=birth(seed)
    n=len(base.energy)
    eligible=d["eligible"]
    f=d["new_color"]=stream(seed,40).integers(2,size=n)
    draws=stream(seed,41).random((24,n))
    d["u"]=draws[0]
    calendars=calendar(seed)
    print(seed,"at256",d["living"].sum(),"enter",eligible.sum(),flush=True)
    for idx,label in enumerate(JUVENILE):
        e,z=deepcopy(base),Reader(seed)
        seq=calendars[idx]
        youth(e,z,d["old"],seq)
        d[label+"_history"]=seq
        for attr in ("w","u","b","hist"):
            d[label+"_"+attr]=getattr(z,attr)[eligible]
        for mode in ("normal","once","reverse"):
            rows=adult(deepcopy(e),deepcopy(z),f,mode!="normal",draws,mode)
            pre=label+"_"+mode+"_"
            for key,val in rows.items():
                d[pre+key]=val[eligible]
            print(label,mode,round(rows["p"][eligible].mean(),4),
                  rows["alt"][eligible].sum(),rows["alive"].sum(),flush=True)
        for key in ("p","alt","scores","energy"):
            np.testing.assert_array_equal(d[label+"_once_"+key],d[label+"_reverse_"+key])
    for mode in ("normal","once","reverse"):
        for key in ("half","energy"):
            np.testing.assert_array_equal(d["runs_"+mode+"_"+key],d["scattered_"+mode+"_"+key])
    np.savez_compressed(OUT/f"orchard-{seed}.npz",**d)


if __name__=="__main__":
    for seed in map(int,sys.argv[1:] or SEEDS):
        run(seed)


