"""001-H. The toy bench knows the rules. Player only sees what she presses."""
from pathlib import Path
import sys
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/"causality"))
from continuation import resume, arrays
from mechanism import SEEDS, SETS, entry
# Upstream loaders prepend earlier experiments, which also have transfer and make_view.
sys.path.insert(0,str(ROOT))

MODES=("shared","reverse","blind","surprise","gain")
FORKS=("same","new","coin","swap")
SIMPLE,COMPLEX,RANDOM,REST=range(4)
BEFORE,AFTER=720,360
SECONDS=5
K=16
SOURCES=((1,0),(0,1))
WINDOW=120


def world(seed,n,source,after=AFTER):
    # Cue and result draws are coupled by decision time and physical shell.
    # The player's random draws live on separate streams.
    rng=lambda stream: np.random.default_rng([510,seed,source,stream])
    perm=rng(1).permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
    rule=rng(2).permuted(np.broadcast_to(np.arange(K),(n,K)),axis=1)<K//2
    shape=(BEFORE+after,n)
    cue=rng(3).integers(K,size=shape+(3,),dtype=np.uint8)
    noise=rng(4).integers(2,size=shape+(3,),dtype=np.uint8).astype(bool)
    choose=rng(5).random(shape+(2,))
    key=rng(6).integers(2,size=shape,dtype=np.uint8)
    return perm,rule,cue,noise,choose,key


def feedback(kind,old,coin,fork,first):
    # kind is the hidden mechanism originally inside that shell.
    same=(kind==SIMPLE) | ((kind==COMPLEX)&old) | ((kind==RANDOM)&coin)
    if fork=="new":
        same=np.where(kind==COMPLEX,~old,same)
    elif fork=="coin":
        same=np.where(kind==COMPLEX,np.where(first,~old,coin),same)
    elif fork=="swap":
        same=np.where(kind==RANDOM,old,np.where(kind==COMPLEX,coin,same))
    return same


class Player:
    def __init__(self,life,numbered=False,freeze=False):
        self.life=life
        self.n=n=life.n
        self.r=life.idx
        # Settle G once, then all play/rest intervals have zero net energy change.
        life.rest.settle(life.room.energy,life.room.alive)
        b=life.base
        b.hist=np.pad(b.hist,((0,0),(0,3),(0,0)))
        # Initialize an action readout from the very same G weights as prediction.
        self.v=b.u.copy()
        self.fast=np.full((n,3,K),.5)
        self.slow=self.fast.copy()
        self.visits=np.zeros((n,3,K),np.int16)
        self.error=np.zeros((n,3))
        self.progress=np.zeros((n,3))
        self.numbered=numbered
        self.freeze=freeze
        self.add_gain=self.add_error=0.
        if numbered:
            self.history=np.zeros((n,3,K,4))

    def prior(self,hist=None):
        b=self.life.base
        # Batch the three calls to Association.predict with identical blank handling.
        if hist is None:
            hist=b.hist[:,2:]
        h=np.tanh(np.einsum('ni,nij->nj',b.z,b.m[:,:6])[:,None,:]+b.m[:,None,-1,:]+
                  np.einsum('nki,nij->nkj',hist,b.m[:,6:10]))
        blank=hist[:,:,-1]==0
        def read(u):
            y=np.einsum('nki,ni->nk',h,u[:,:8])+u[:,8,None]
            return np.where(blank,.5,1/(1+np.exp(-y)))
        return h,read(b.u),read(self.v)

    def p_same(self,q,reverse):
        # All toys use the same mixture, including the random toy.
        return .9*self.fast+.1*(1-q if reverse else q)[:,:,None]

    def choose(self,mode,utility,draw,strength=1.):
        rest=self.life.rest
        q=rest.total/(1+rest.count)
        if mode in ("shared","reverse"):
            score=(utility-.5)*5/.48
            if self.add_gain:
                score+=self.add_gain*np.maximum(0,self.progress)
            if self.add_error:
                score+=self.add_error*self.error
        elif mode=="surprise":
            score=10*self.error
        elif mode=="gain":
            score=40*np.maximum(0,self.progress)
        elif mode=="blind":
            score=np.zeros_like(utility)
        else:
            raise ValueError(mode)
        weights=np.exp(np.clip(strength*score,-6,6))
        # One decision to be active versus resting, then a toy conditional on play.
        odds=np.exp(np.clip(q[:,0]-q[:,1],-12,12))*weights.mean(1)
        active=draw[:,0]<.05+.9*odds/(1+odds)
        p=.02+.94*weights/weights.sum(1,keepdims=True)
        slot=(draw[:,1]>p[:,0]).astype(int)+(draw[:,1]>p[:,:2].sum(1))
        return slot,active

    def observe(self,mode,slot,active,cue,same,h,p):
        life=self.life
        r=self.r
        a=r[active]
        j=slot[active]
        x=a,j,cue[active]
        y=same[active].astype(float)
        old=self.slow[x]
        # Both forecasts are scored against the same fresh outcome BEFORE fitting it.
        loss=(y-p[active])**2
        self.error[a,j]+=.125*(loss-self.error[a,j])
        self.progress[a,j]+=.125*((old-y)**2-loss-self.progress[a,j])
        self.fast[x]+=.55*(y-self.fast[x])
        self.slow[x]+=.14*(y-old)
        self.visits[x]+=1
        # The value head is trained on neutral outcomes, even after a perfect prediction.
        hidden=h[a,j]
        v=self.v[a]
        raw=(v[:,:8]*hidden).sum(1)+v[:,8]
        gradient=.12*(.5-1/(1+np.exp(-raw)))
        if not self.freeze:
            self.v[a,:8]+=gradient[:,None]*hidden
            self.v[a,8]+=gradient
        life.base.see(2+slot,~same if mode=="reverse" else same,active)
        if self.numbered:
            self.history[x]=life.base.hist[a,2+j]
        # G's two-option experience gets another zero return. No new pending trip.
        life.rest.count[r,(~active).astype(int)]+=1
        life.at+=SECONDS


def probes(player,perm,rule,mode,fork):
    # Evaluate all cues in a frozen state. No signals go back to the agent.
    if player.numbered:
        _,q,_=player.prior(player.history.reshape(player.n,3*K,4))
        q=q.reshape(player.n,3,K)
        probs=.9*player.fast+.1*(1-q if mode=="reverse" else q)
    else:
        _,q,_=player.prior()
        probs=player.p_same(q,mode=="reverse")
    p=probs[player.r[:,None],np.argsort(perm,axis=1)]
    truth=np.stack((np.ones_like(rule,float),rule,np.full_like(rule,.5,float)),axis=1)
    if fork=="new":
        truth[:,1]=1-truth[:,1]
    if fork in ("coin","matched"):
        truth[:,1]=.5
    if fork=="swap":
        truth=truth[:,[0,2,1]]
    acc=np.where(p==.5,.5,np.where(p>.5,truth,1-truth))
    brier=truth*(1-p)**2+(1-truth)*p**2
    return np.stack([acc.mean(2),brier.mean(2)],2).astype(np.float32)


def segment(player,env,mode,fork,t0,t1,strength=1.):
    perm,rule,cues,noise,draw,keys=env
    n=player.n
    r=player.r
    first=np.ones(n,bool)
    if fork=="matched":
        unseen=np.ones((n,K),bool)
    # Per decision: original shell type (rest=3), cue, key, same-side light, pre-prediction.
    log=np.zeros((n,t1-t0,5),np.uint8)
    checks=[]
    for t in range(t0,t1):
        if player.numbered:
            player.life.base.hist[:,2:]=player.history[r[:,None],np.arange(3),cues[t]]
        h,q,v=player.prior()
        slot,active=player.choose(mode,v,draw[t],strength)
        kind=np.where(active,perm[r,slot],REST)
        cue=cues[t,r,slot]
        p=.9*player.fast[r,slot,cue]+.1*(1-q[r,slot] if mode=="reverse" else q[r,slot])
        same=feedback(kind,rule[r,cue],noise[t,r,slot],fork,first)
        if fork=="matched":
            # Couple the first response to EACH cue with its stable counterpart.
            repeated=(kind==COMPLEX)&~unseen[r,cue]
            same=np.where(repeated,noise[t,r,slot],same)
            unseen[r,cue]&=kind!=COMPLEX
        first &= kind!=COMPLEX
        player.observe(mode,slot,active,cue,same,h,p)
        record=log[:,t-t0]
        record[:,0]=kind
        record[:,1]=cue*active
        record[:,2]=keys[t]*active
        record[:,3]=same*active
        record[:,4]=np.rint(250*p)*active
        if (t+1-t0)%WINDOW==0:
            checks.append(probes(player,perm,rule,mode,fork))
    return log,np.stack(checks,1)


def save_player(player,seed,source,mode,env):
    life=player.life
    z=dict(arrays(life))
    for name in ("fast","slow","visits","v","error","progress"):
        z[name]=getattr(player,name)
    if player.numbered:
        z["history"]=player.history
    z.update(perm=env[0],rule=env[1],index=entry(seed)["index"][SOURCES[source][0]])
    np.savez_compressed(OUT/f"memory-{source}-{mode}-{seed}.npz",**z)


def restore(seed,source=0,mode="numbered"):
    player=Player(resume(seed,*SOURCES[source]),mode=="numbered")
    with np.load(OUT/f"memory-{source}-{mode}-{seed}.npz") as z:
        for k,x in arrays(player.life):
            x[:]=z[k]
        for name in ("fast","slow","visits","v","error","progress"):
            getattr(player,name)[:]=z[name]
        if player.numbered:
            player.history[:]=z["history"]
        return player,z["perm"],z["rule"]


def session(seed,source=0,numbered=False):
    life=resume(seed,*SOURCES[source])
    assert life.room.alive.all()
    env=world(seed,life.n,source)
    data=dict(index=entry(seed)["index"][SOURCES[source][0]],perm=env[0],rule=env[1],
              start=life.at,energy=life.room.energy)
    for label in (("shared","reverse","frozen") if numbered else MODES):
        mode="shared" if label=="frozen" else label
        player=Player(deepcopy(life),numbered,label=="frozen")
        log,tests=segment(player,env,mode,"same",0,BEFORE)
        data[label]=log
        data[label+"_probe"]=tests
        assert np.array_equal(life.at+SECONDS*BEFORE,player.life.at)
        assert np.array_equal(life.room.energy,player.life.room.energy)
        if numbered and label=="shared":
            save_player(player,seed,source,"numbered",env)
        elif not numbered and mode in ("shared","gain"):
            save_player(player,seed,source,mode,env)
        for fork in FORKS:
            post,probe=segment(deepcopy(player),env,mode,fork,BEFORE,BEFORE+AFTER)
            data[label+"_"+fork]=post
            data[label+"_"+fork+"_probe"]=probe
        mode=label
        base=data[mode+"_same"]
        if mode=="blind":
            for fork in FORKS[1:]:
                np.testing.assert_array_equal(data[mode+"_"+fork][:,:,0],base[:,:,0])
        for fork in ("new","coin"):
            alt=data[mode+"_"+fork]
            prior=np.cumsum(base[:,:,0]==COMPLEX,axis=1)==0
            np.testing.assert_array_equal(base[prior],alt[prior])
            np.testing.assert_array_equal((alt[:,:,0]==COMPLEX).argmax(1),(base[:,:,0]==COMPLEX).argmax(1))
        seen=base[:,:,0]==COMPLEX
        ix=np.where(seen.any(1))[0],seen.argmax(1)[seen.any(1)]
        np.testing.assert_array_equal(data[mode+"_new"][ix],data[mode+"_coin"][ix])
        np.testing.assert_array_equal(data[mode+"_new"][ix][:,3],1-base[ix][:,3])
    prefix="number" if numbered else "play"
    np.savez_compressed(OUT/f"{prefix}-{source}-{seed}.npz",**data)
    print("saved",source,seed,life.n,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        for source in (0,1):
            list(pool.map(session,SEEDS,[source]*len(SEEDS),["--numbered" in sys.argv]*len(SEEDS)))
