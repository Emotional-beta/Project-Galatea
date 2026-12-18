"""001-I. A paired early or late fruit, no extra calories, no cross-island learning."""
import sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/"play"))
import playroom as h
from verify_baseline import initialize
from learn import Association, initial
from initiative import Rest
sys.path.insert(0,str(ROOT))
SEEDS,SETS=h.SEEDS,h.SETS
N=1024
STEPS=960
PERIOD=80
K=h.K
ARMS=("stable","replay","change","shadow")
CONTROL="untrained"


def rng(seed,channel):
    return np.random.default_rng([511,seed,channel])


def newborn(seed,n=N):
    env=initialize(seed,"half",True,n).env
    # No fruit sequence or learned weights. Empty six-channel context.
    b=Association(initial(seed,n),np.zeros((n,3),int))
    b.z.fill(0.)
    body=SimpleNamespace(energy=env.energy.copy(),alive=env.alive.copy())
    return SimpleNamespace(n=n,idx=np.arange(n),at=np.zeros(n,int),room=body,
                           base=b,rest=Rest(n,"learn"))


def reshape_rule(rule,numbers):
    # Four of the eight same-side and four of the eight opposite-side symbols change.
    sorted_idx=(rule+numbers).argsort(axis=2)[:,:,[0,1,2,3,8,9,10,11]]
    np.put_along_axis(rule,sorted_idx,~np.take_along_axis(rule,sorted_idx,axis=2),axis=2)


def layout(seed,n):
    x=rng(seed,1)
    slots=x.permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
    rule=x.permuted(np.broadcast_to(np.arange(K),(n,3,K)),axis=2)<8
    return slots,rule


def decode(code):
    # choice of tree, button, correctly lit target, early fruit, identifier, same, target
    return np.stack([code&3,(code>>2)&1,(code>>3)&1,(code>>4)&1,(code>>5)&15,
                     (code>>9)&1,(code>>10)&1],axis=-1).astype(np.uint8)


def train(life,seed,changing=False,replay=None,steps=STEPS,period=PERIOD,stream=None):
    n=life.n
    r=life.idx
    p=h.Player(life,numbered=True,freeze=True)
    p.v.fill(0.)  # neutral estimate at birth
    slots,rule=layout(seed,n)
    rel=np.array([1.,.8,.5])[slots]
    changes=rng(seed,2)
    # Both regimes use paired draws. Recipient actions, targets and sensory noise
    # are independent of the donor. Only meal times come from the donor.
    random=rng(seed,stream if stream is not None else (11 if replay is None else 12))
    codes=np.empty((n,steps),np.uint16)
    start=life.room.energy.copy()
    for t in range(steps):
        if changing and t and t%period==0:
            reshape_rule(rule,changes.random(rule.shape))
        cues=random.integers(K,size=(n,3))
        choose,tie,target,trust,explore=random.random((5,n))
        life.base.hist[:,2:]=p.history[r[:,None],np.arange(3),cues]
        hidden,guess,estimate=p.prior()
        # A meal round always offers three choices. Holding the button is already possible.
        scores=(estimate-.5)*5/.48
        mass=np.exp(scores)
        prob=.02+.94*mass/mass.sum(1,keepdims=True)
        slot=(choose[:,None]>prob[:,:2].cumsum(1)).sum(1)
        cue=cues[r,slot]
        forecast=.9*p.fast[r,slot,cue]+.1*guess[r,slot]
        # Pick a button from prediction only. No table answer enters the choice.
        expects_same=np.where((forecast==.5)|(explore<.06),tie<.5,forecast>.5)
        want=target<.5
        key=want^~expects_same
        same=rule[r,slot,cue]^(trust>=rel[r,slot])
        correct=(key^~same)==want
        early=correct if replay is None else replay[:,t]
        # Energy immediately before the second half of a ten-second round.
        life.room.energy+=10*early-5
        assert (life.room.energy>0).all()
        outcome=(life.room.energy-start+5)/10
        # H's prediction and action readouts share a hidden layer. The value output
        # is fitted only to the first-half energy change, never to forecast progress.
        v=p.v
        y=hidden[r,slot]
        raw=(v[:,:8]*y).sum(1)+v[:,8]
        grad=.12*(outcome-1/(1+np.exp(-raw)))
        v[:,:8]+=grad[:,None]*y
        v[:,8]+=grad
        p.observe("shared",slot,life.room.alive,cue,same,hidden,forecast)
        life.room.energy+=10*(~early)-5
        life.at+=5
        assert np.array_equal(life.room.energy,start)
        codes[:,t]=slot+4*key+8*correct+16*early+32*cue+512*same+1024*want
    # Adult toy histories start empty. Carry only learned parameters, body and clock.
    return dict(m=life.base.m,u=life.base.u,v=p.v,z=life.base.z,energy=life.room.energy,at=life.at,
                code=codes)


def run(seed):
    born=newborn(seed)
    saved={"initial_m":born.base.m,"initial_u":born.base.u,"energy":born.room.energy,
           "slot":layout(seed,N)[0]}
    for offset in (0,2):
        donor=train(deepcopy(born),seed,offset==2)
        meal=((donor["code"]>>4)&1).astype(bool)
        paired=train(deepcopy(born),seed,offset==2,meal)
        np.testing.assert_array_equal(meal,((paired["code"]>>4)&1).astype(bool))
        for name,records in zip(ARMS[offset:offset+2],(donor,paired)):
            for k,x in records.items():
                saved[name+"_"+k]=x
    np.savez_compressed(OUT/f"child-{seed}.npz",**saved)
    print("grown",seed,flush=True)


def enter(seed,arm,archive=None):
    life=newborn(seed)
    if arm==CONTROL:
        player=h.Player(life,True)
        player.v.fill(0.)
        return player
    if archive is None:
        with np.load(OUT/f"child-{seed}.npz") as z:
            return load_parameters(life,arm,z)
    return load_parameters(life,arm,archive)


def load_parameters(life,arm,z):
    for k in ("m","u","z"):
        getattr(life.base,k)[:]=z[arm+"_"+k]
    life.room.energy[:]=z[arm+"_energy"]
    life.at[:]=z[arm+"_at"]
    player=h.Player(life,True)
    player.v[:]=z[arm+"_v"]
    return player


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
