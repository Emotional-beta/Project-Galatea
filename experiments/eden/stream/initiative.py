"""Let post-failure time allocation be learned from the next return's energy."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from island import Start,ORIGINAL,REPEAT,OUT,scene,Room,make,probability
from perception import reliability
from contact import Touch
from mixed_stream import stream,select,observe,pool


class Rest:
    def __init__(self,n,method):
        self.r=np.arange(n)
        self.method=method
        self.total=np.zeros((n,2))
        self.count=np.zeros((n,2))
        self.waited=np.zeros(n,bool)
        self.pending=np.zeros(n,bool)
        self.start=np.zeros(n)
        self.metrics=np.zeros((n,4),int)

    def settle(self,energy,returned):
        valid=self.pending & returned
        ix=self.r[valid],self.waited[valid].astype(int)
        self.total[ix]+=energy[valid]-self.start[valid]
        self.count[ix]+=1
        self.pending[:]=False

    def choose(self,energy,blocked,draw):
        # Two equally valued options initially. No external reward or time label.
        q=self.total/(1+self.count)
        p=.05+.9/(1+np.exp(q[:,0]-q[:,1]))
        if self.method=="coin":
            p[:]=.5
        if self.method=="go":
            p[:]=0
        if self.method=="stay":
            p[:]=1
        self.waited=blocked & (draw<p)
        early=(self.metrics[:,0]+self.metrics[:,2])<4
        self.metrics[:,0]+=early&blocked
        self.metrics[:,1]+=early&self.waited
        self.metrics[:,2]+=~early&blocked
        self.metrics[:,3]+=~early&self.waited
        self.start=energy.copy()
        self.pending=blocked.copy()
        return self.waited


def journey(b,w,arm,method,forecast=None):
    n=b.n
    end=len(w.senses)-1
    idx=np.arange(n)
    room=Room(b.seed,b.energy)
    base=make(b,"middle",arm)
    pace=Rest(n,method)
    moves=np.random.default_rng([507,b.seed,1])
    delays=np.random.default_rng([507,b.seed,2])
    if forecast is None:
        reader=Touch(n,False)
        raw=np.pad(w.senses[:,:,[0,1,2,3,4,5,7]],((13,0),(0,0),(0,0)))
    t=np.zeros(n,int)
    energy=room.energy
    while (active:=room.alive & (t<end)).any():
        if forecast is None:
            x=raw[t[:,None]+np.arange(13,-1,-1),idx[:,None]].reshape(n,-1)
            p=reader.predict(x)
            trust=reliability(p)
        else:
            prob=forecast[t,idx]
            p=np.column_stack((1-prob,prob))
            trust=np.clip(t/48,0,1)[:,None]
        values=base.values()*(1-trust)+p*trust
        alt=(moves.random(n)<probability(values))&active
        touched=active&(energy>1)&(t+2<=end)
        ok=(w.senses[np.minimum(t+2,end),idx,6]>0)==alt
        opened=room._operate(alt,room.action,ok)&touched
        needed=np.where(opened,8,3)
        spent=np.minimum(needed,end-t)
        fed=opened&(energy>7)&(spent==8)
        energy[active]=np.clip(energy[active]-spent[active]+10*fed[active],0,160)
        t[active]+=spent[active]
        room.alive&=energy>0
        base.see(alt.astype(int),opened,touched&room.alive)
        if forecast is None:
            reader.see(x,p,alt,opened,touched&room.alive)
        back=active & room.alive & (spent==needed)
        pace.settle(energy,back)
        rest=pace.choose(energy,back & ~opened & (t<end),delays.random(n))
        pause=np.minimum(end-t,5*rest)
        energy[:]=np.maximum(energy-pause,0)
        t+=pause
        room.alive&=energy>0
    return np.column_stack((room.alive,pace.metrics,energy)).astype(np.int16)


def task(seed):
    b=Start(seed)
    out={}
    for kind in ("change","null","mix"):
        if kind=="mix" and seed in ORIGINAL:
            continue
        if kind=="mix":
            w,_=stream(seed,b.n)
            p=observe(w.senses,targets=(6,))["p"][:,:,0]
            prediction,_=select(p,pool(w.senses),w.senses[:,:,6])
        else:
            w=scene(b,kind)
            prediction=None
        for method in ("stay","go","coin","learn"):
            y=np.stack([journey(b,w,a,method,prediction) for a in (0,1)])
            if method in ("stay","go"):
                wait=8 if method=="stay" else 3
                path="mixed" if kind=="mix" else "contact"
                name=f"learn_{wait}" if kind=="mix" else f"{kind}_0_{wait}_0"
                with np.load(OUT/f"{path}-{seed}.npz") as f:
                    np.testing.assert_array_equal(f[name][:,0],y[:,:,0])
            out[kind+"_"+method]=y
    np.savez_compressed(OUT/f"initiative-{seed}.npz",**out)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(task,ORIGINAL+REPEAT))
