"""Occlude the latch. Learn only from the outcome of the operation actually attempted."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from island import ORIGINAL,REPEAT,OUT,Start,scene,Room,make,probability
from perception import reliability


class Touch:
    def __init__(self,n,known):
        self.known=known
        self.r=np.arange(n)
        self.w=np.zeros((n,2,14*7),np.float32)
        self.mass=np.zeros((n,2))
        self.loss=np.zeros((n,2))

    def predict(self,x):
        k=np.abs(self.w).argmax(2)
        score=np.take_along_axis(self.w,k[:,:,None],axis=2)[:,:,0]/np.maximum(self.mass,14)
        z=np.take_along_axis(x,k,axis=1)
        return (1+z*score)/2

    def see(self,x,p,alt,opened,active):
        chosen=alt[:,None]==np.array([False,True])
        # An optional explicit assumption lets an observed opening rule out the other door.
        observed=active[:,None] & (chosen | self.known)
        y=np.where(chosen,opened[:,None],~opened[:,None])*2-1
        self.loss=np.maximum(0,self.loss+np.where(observed,np.where((2*p-1)*y<-.55,1.,-.25),0.))
        bad=self.loss>=3
        self.mass[bad]=0
        self.loss[bad]=0
        self.w[bad]=0
        self.w*=np.where(observed,.96,1.)[:,:,None]
        self.w+=x[:,None,:]*(observed*y)[:,:,None]
        self.mass+=observed*(1-.04*self.mass)


def run(b,w,arm,known,wait,maintain):
    n=b.n
    room=Room(b.seed,b.energy)
    actor=make(b,"middle",arm)
    reader=Touch(n,known)
    idx=np.arange(n)
    end=len(w.senses)-1
    # No latch channel, no imputation from future frames.
    raw=np.pad(w.senses[:,:,[0,1,2,3,4,5,7]],((13,0),(0,0),(0,0)))
    t=np.zeros(n,int)
    food=t.copy()
    trips=t.copy()
    recent=t.copy()
    good=t.copy()
    random=np.random.default_rng([507,b.seed,1])
    while (active:=room.alive & (t<end)).any():
        x=raw[t[:,None]+np.arange(13,-1,-1),idx[:,None]].reshape(n,-1)
        p=reader.predict(x)
        trust=reliability(p)
        values=actor.values()*(1-trust)+trust*p
        alt=(random.random(n)<probability(values)) & active
        timing=(t+2<=end)&(room.energy>1)&active
        access=(w.senses[np.minimum(t+2,end),idx,6]>0)==alt
        opened=room._operate(alt,room.action,access)&timing
        duration=np.minimum(np.where(opened,8,wait),end-t)
        fed=opened & (room.energy>7)&(duration==8)
        if not maintain:
            room.energy[active]=np.clip(room.energy[active]-duration[active]+10*fed[active],0,160)
            room.alive&=room.energy>0
        # Prequential success rates on funded copies are scored on attempted doors.
        late=(t>=end-256)&timing
        recent+=late
        good+=late&opened
        food+=fed
        trips+=timing
        actor.see(alt.astype(int),opened,timing&room.alive)
        reader.see(x,p,alt,opened,timing&room.alive)
        t[active]+=duration[active]
    return np.stack([room.alive,trips,food,recent,good]).astype(np.int16)


def experiment(seed):
    b=Start(seed)
    d={}
    for kind in ("stable","change","null"):
        w=scene(b,kind)
        for known in (False,True):
            for wait in (3,8):
                for maintain in (False,True):
                    d[f"{kind}_{int(known)}_{wait}_{int(maintain)}"]=np.array(
                        [run(b,w,a,known,wait,maintain) for a in (0,1)])
    np.savez_compressed(OUT/f"contact-{seed}.npz",**d)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(experiment,ORIGINAL+REPEAT))
