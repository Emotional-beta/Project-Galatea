"""No food outcomes enter either adult hour. All branches have the same new toys and draws."""
from grow import (h,SEEDS,N,K,OUT,ARMS,CONTROL,np,deepcopy,ProcessPoolExecutor,enter,rng)
from matched import replace_half

LENGTH=720
BASE=(*ARMS,CONTROL)
ALL=(*BASE,"positive")
TOY_SEED=101
CLONE_SEED=102
FIELDS=("fast","slow","visits","history","error","progress","v")


def save_adult(p,seed,name):
    data={k:getattr(p,k) for k in FIELDS}
    life=p.life
    for obj,keys in ((life.base,("m","u","z","hist")),(life.rest,("total","count")),
                     (life.room,("energy","alive")),(life,("at",))):
        for k in keys:
            data[k]=getattr(obj,k)
    np.savez_compressed(OUT/f"adult-{name}-{seed}.npz",**data)


def resume_adult(seed,name="stable"):
    p=enter(seed,name)
    life=p.life
    with np.load(OUT/f"adult-{name}-{seed}.npz") as z:
        for k in FIELDS:
            getattr(p,k)[:]=z[k]
        for obj,keys in ((life.base,("m","u","z","hist")),(life.rest,("total","count")),
                         (life.room,("energy","alive")),(life,("at",))):
            for k in keys:
                getattr(obj,k)[:]=z[k]
    return p


def copies(p,perm):
    # Match prior experience, including all personal forecasts, counts and rewards.
    src=(perm==1).argmax(1)
    for x in (p.fast,p.slow,p.visits,p.history,p.error,p.progress,p.life.base.hist[:,2:]):
        x[:]=x[p.r,src][:,None]


def score(p,perm,old,new,rev):
    _,q,_=p.prior(p.history.reshape(p.n,3*K,4))
    q=q.reshape(p.n,3,K)
    probs=.9*p.fast+.1*(1-q if rev else q)
    probs=probs[p.r[:,None],np.argsort(perm,axis=1)]
    truth=np.stack([old,new,np.full_like(old,.5,float)],1)
    return np.stack([np.where(probs==.5,.5,np.where(probs>.5,truth,1-truth)).mean(2),
                     (truth*(1-probs)**2+(1-truth)*probs**2).mean(2)],2)


def three(player,env,old,new,mode="shared",length=LENGTH):
    # Slots are new independent permutations. Equal memories, no copied object preferences.
    perm,_,cue,noise,draw,key=env
    r=player.r
    visits=np.zeros_like(old)
    picks=np.empty((player.n,length),np.uint8)
    probes=[]
    for t in range(length):
        player.life.base.hist[:,2:]=player.history[r[:,None],np.arange(3),cue[t]]
        hidden,q,v=player.prior()
        slot,active=player.choose(mode,v,draw[t])
        kind=np.where(active,perm[r,slot],3)
        c=cue[t,r,slot]
        p=.9*player.fast[r,slot,c]+.1*(1-q[r,slot] if mode=="reverse" else q[r,slot])
        # The first response from each symbol of the unstable toy matches the changed toy.
        a=old[r,c]
        b=new[r,c]
        same=np.where(kind==0,a,np.where((kind==2)&visits[r,c],noise[t,r,slot],b))
        visits[r,c]|=kind==2
        player.observe(mode,slot,active,c,same,hidden,p)
        picks[:,t]=kind
        if (t+1)%120==0:
            probes.append(score(player,perm,old,new,mode=="reverse"))
    return picks,np.stack(probes,1).astype(np.float32)


def run(seed):
    first=h.world(seed,N,TOY_SEED)
    second=h.world(seed,N,CLONE_SEED)
    alt=replace_half(first[1],seed,CLONE_SEED)
    data=dict(perm=first[0],rule=first[1],target=alt,perm_second=second[0])
    with np.load(OUT/f"child-{seed}.npz") as archive:
        for name in BASE:
            p=enter(seed,name,archive)
            initial=p.life.room.energy.copy()
            begin=p.life.at.copy()
            log,frozen=h.segment(p,first,"shared","same",0,LENGTH)
            data[name+"_first"]=log[:,:,0].copy()
            data[name+"_probe"]=frozen
            if name in ARMS:
                save_adult(p,seed,name)
            np.testing.assert_array_equal(p.life.room.energy,initial)
            np.testing.assert_array_equal(p.life.at,begin+5*LENGTH)
            copies(p,first[0])
            if name=="stable":
                pos=deepcopy(p)
                pos.add_gain=40.
                data["positive_second"],data["positive_check"]=three(pos,second,first[1],alt)
            data[name+"_second"],data[name+"_check"]=three(p,second,first[1],alt)
            np.testing.assert_array_equal(p.life.room.energy,initial)
            np.testing.assert_array_equal(p.life.at,begin+10*LENGTH)
    np.savez_compressed(OUT/f"play-{seed}.npz",**data)
    print("played",seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
