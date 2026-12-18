"""Post hoc: variable time, combine competing predictions, shorten a failed outing."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from island import Start,ORIGINAL,REPEAT,scene,make,Room,OUT,probability
from perception import observe,reliability


def pool(senses):
    # Learn correlations from all 8 channels at lags 2..16 with no phase resets.
    # Weak effects below 0.2 are shrunk to zero, others vote in proportion to excess.
    n=senses.shape[1]
    hist=np.zeros((n,17,8),np.float32)
    w=np.zeros((n,15,8),np.float32)
    pred=np.zeros((len(senses),n),np.float32)
    mass=0.
    for t,x in enumerate(senses):
        hist[:,1:]=hist[:,:-1]
        hist[:,0]=x
        mass=.992*mass+1
        w*=.992
        w+=hist[:,2:]*x[:,6,None,None]
        score=w/max(24,mass)
        effect=np.maximum(np.abs(score)-.2,0.)
        weight=effect*np.sign(score)
        total=effect.sum((1,2))
        guess=(weight*hist[:,:-2]).sum((1,2))/np.maximum(total,.65)
        pred[t]=(1+guess)/2
    return pred


def play(b,w,arm,p,wait,blend):
    """An unsuccessful try always costs at least 3 seconds. No energy is given back."""
    n=b.n
    ids=np.arange(n)
    ticks=len(w.senses)-1
    room=Room(b.seed,b.energy)
    model=make(b,"middle",arm)
    t=np.zeros(n,int)
    alive=room.alive
    energy=room.energy
    trips=t.copy()
    food=t.copy()
    opening=t.copy()
    random=np.random.default_rng([507,b.seed,1])
    while (active:=alive & (t<ticks)).any():
        start=t.clip(0,ticks-2)
        values=model.values()
        if p is not None:
            q=p[start,ids]
            trust=(np.clip(start/48,0,1) if blend else reliability(q))[:,None]
            values=values*(1-trust)+trust*np.column_stack((1-q,q))
        alt=random.random(n)<probability(values)
        # The learned door operation is reused. Only the mechanical state at contact matters.
        ok=(w.senses[start+2,ids,6]>0)==alt
        opened=room._operate(alt,room.action,ok)&active&(energy>1)&(t+2<=ticks)
        duration=np.minimum(np.where(opened,8,wait),ticks-t)
        fed=opened&(energy>7)&(duration==8)
        trips+=active
        opening+=opened
        food+=fed
        energy[active]=np.clip(energy[active]-duration[active]+10*fed[active],0,160)
        alive&=energy>0
        model.see(alt.astype(int),opened,active&alive)
        t[active]+=duration[active]
    return np.stack((alive,trips,food,opening)).astype(np.int16)


def experiment(seed):
    b=Start(seed)
    data={}
    for kind in ("jitter","stable","null","change"):
        w=scene(b,kind)
        options={"detect":observe(w.senses,targets=(6,))["p"][:,:,0],"pooled":pool(w.senses)}
        if kind=="jitter":
            options["steady"]=observe(w.senses,targets=(6,),alarm=False,limit=16)["p"][:,:,0]
        y=w.senses[2:,:,6]>0
        for key,p in options.items():
            v=p[-258:-2]
            data[kind+"_"+key+"_acc"]=((v>.5)==y[-256:]).mean(0)
            data[kind+"_"+key+"_loss"]=((v-y[-256:])**2).mean(0)
            for wait in (8,3):
                stats=np.stack([play(b,w,a,p,wait,key=="pooled") for a in (0,1)])
                if wait==8 and key=="detect":
                    with np.load(OUT/f"island-{seed}.npz") as prev:
                        prefix="detect" if kind=="change" else kind
                        for j,name in enumerate(("live","trips","meals")):
                            np.testing.assert_array_equal(stats[:,j],prev[prefix+"_"+name])
                data[f"{kind}_{key}_{wait}"]=stats
    np.savez_compressed(OUT/f"pace-{seed}.npz",**data)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(experiment,ORIGINAL+REPEAT))
