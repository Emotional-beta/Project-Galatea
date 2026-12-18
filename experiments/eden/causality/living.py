"""Carry 001-F Touch, Rest, body and personal neural memories into three paired worlds."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from mechanism import SEEDS,OUT,entry,generator,act,np
from inherit import Room,Rest,Touch,Start,make,reliability,paired

WARM=24
LENGTH=192
MODES=("mark","merge","none")
NAMES=("direct","detour","switch")


def draw(p,u):
    return (p.cumsum(axis=1)[:,:-1]<u[:,None]).sum(axis=1)


class Life:
    def __init__(self,seed,arm):
        b=Start(seed)
        z=entry(seed)
        take=paired(seed)
        self.n=n=take.sum()
        self.idx=np.arange(n)
        self.room=Room(seed,b.energy)
        for key in ("energy","alive","side","_mechanism","action"):
            setattr(self.room,key,getattr(self.room,key)[take].copy())
        self.room.energy[:]=z["energy"][arm]
        self.room._rows=self.idx
        self.base=make(b,"middle",arm)
        self.base.r=self.idx
        self.rest=Rest(n,"learn")
        self.touch=Touch(n,False)
        for obj,keys in ((self.rest,("total","count")),(self.touch,("w","mass","loss")),
                         (self.base,("m","u","hist","z"))):
            for k in keys:
                setattr(obj,k,z[k][arm].copy())
        self.at=z["at"][arm].copy()
        self.count=np.zeros((n,4))
        self.hits=np.zeros_like(self.count)
        self.seed=seed

    def estimate(self,lamp,mode,x):
        # F supplies the prior on a new outlet. The new memory records attempts
        # under darkness, natural light, detour, and optionally manual light.
        p=self.touch.predict(x)
        w=reliability(p)
        q=w*p+(1-w)*self.base.values()
        # The unseen effect of the new switch has a neutral prior.
        prior=np.column_stack((q[:,0],q[:,0],q[:,1],np.full(self.n,.5)))
        success=(self.hits+2*prior)/(self.count+2)
        index=np.column_stack((lamp,np.full(self.n,2),np.full(self.n,3 if mode=="mark" else 1))).astype(int)
        # +2 after eating through A, -3 after a failed push; B costs two extra seconds.
        values=5*success[self.idx[:,None],index]-3-np.array([0.,2.,1.])
        exp=np.exp(values/.48)
        probs=.94*exp/exp.sum(1,keepdims=True)+.06/3
        return p,success,index,exp,probs

    def journey(self,kind,mode):
        # One row per island, no shared policy updates. Cue is held stable for an outing.
        r=self.room
        n=self.n
        event=generator(self.seed,10)
        moves=generator(self.seed,11)
        pause=generator(self.seed,12)
        raw=generator(self.seed,13)
        elapsed=np.zeros(n,int)
        log=[]
        probes=[]
        for j in range(LENGTH):
            start=r.energy.copy()
            active=r.alive.copy()
            natural=event.random(n)<.5
            # Current lamp plus noninformative sensory background. No latch channel.
            senses=raw.integers(0,2,size=(n,98),dtype=np.int8)*2-1
            senses[:,2]=np.where(natural,1,-1)
            p,success,index,ex,prob=self.estimate(natural,mode,senses)
            can_press=(j>=WARM)&(~natural)&(mode!="none")
            only_two=~can_press
            a=ex[only_two,:2]
            prob[only_two,:2]=.94*a/a.sum(1,keepdims=True)+.03
            prob[only_two,2]=0
            choice=draw(prob,moves.random(n))
            detour=choice==1
            press=choice==2
            visible,unlocked=act(kind,natural,press.astype(int))
            observed=senses.copy()
            observed[:,2]=np.where(visible,1,-1)
            q=self.touch.predict(observed)
            touched=active & (start>1+press)
            opened=r._operate(detour,r.action,detour|unlocked)&touched
            duration=3+5*opened+2*detour+press
            ate=opened&(start>=duration)
            spent=np.minimum(duration,start).astype(int)
            elapsed+=spent*active
            r.energy[active]=np.clip(start[active]-duration[active]+10*ate[active],0,160)
            r.alive &= r.energy>0
            back=r.alive & active
            # The action-aware tracker keeps switched episodes separate.
            ordinary=back & (~press | (mode!="mark"))
            self.base.see(detour.astype(int),opened,ordinary)
            self.touch.see(observed,q,detour,opened,ordinary)
            ix=self.idx[back],index[self.idx[back],choice[back]]
            self.count[ix]+=1
            self.hits[ix]+=opened[back]
            self.rest.settle(r.energy,back)
            wait=self.rest.choose(r.energy,back&~opened,pause.random(n))
            elapsed+=np.minimum(r.energy,wait*5).astype(int)
            r.energy[:]=np.maximum(0,r.energy-wait*5)
            r.alive &= r.energy>0
            log.append(np.stack((natural,choice,opened,active,r.energy,wait,ate),1).astype(np.uint8))
            if j in (WARM-1,WARM+15,LENGTH-1):
                probes.append(np.stack((success[:,0],success[:,1],success[:,3 if mode=="mark" else 1],prob[:,2]),1))
        return np.array(log),np.array(probes,dtype=np.float32),elapsed


def run(seed):
    data={}
    for arm in (0,1):
        life=Life(seed,arm)
        for mode in MODES:
            # The last two mechanisms are deliberately simulated independently.
            paths=[deepcopy(life).journey(kind,mode) for kind in range(3)]
            for key,items in zip(("track","belief","duration"),zip(*paths)):
                for v in items[2:]:
                    np.testing.assert_array_equal(items[1],v)
                if key=="track":
                    np.testing.assert_array_equal(items[0][:WARM],items[1][:WARM])
                    if mode=="none":
                        np.testing.assert_array_equal(items[0],items[1])
                data[f"{arm}_{mode}_{key}"]=np.array(items[:2])
    np.savez_compressed(OUT/f"life-{seed}.npz",**data)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,SEEDS))
