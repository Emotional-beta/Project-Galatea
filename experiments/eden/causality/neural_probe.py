"""A shared, learned readout of the lamp, door, initial move and tray lock."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from questions import Personal,soft,sample,context,experience,NROUND
from mechanism import generator,SEEDS,entry,OUT,act

LENGTH=2*NROUND


class Neural(Personal):
    def __init__(self,n,seed,show):
        super().__init__(n)
        r=generator(seed,71)
        self.w=r.normal(0.,.4,(n,5,12))
        self.v=r.normal(0.,.16,(n,13,4))
        self.show=show
        self.n=n

    def estimate(self,first,light,gate,locked):
        x=np.column_stack((2*first-3,2*light-1,2*gate-1,self.show*(2*locked-1),np.ones(self.n)))
        h=np.tanh(np.einsum('ni,nij->nj',x,self.w))
        y=np.column_stack((h,np.ones(self.n)))
        p=1/(1+np.exp(-np.einsum('ni,nij->nj',y,self.v)))
        return p,x,y

    def update(self,record,query,ate,t):
        p,x,y=record
        row=self.r,query
        rate=.12/(1+t/1200)
        grad=rate*(ate-p[row])
        weights=self.v.transpose(0,2,1)
        dv=weights[row][:,:-1]*(1-y[:,:-1]**2)*grad[:,None]
        self.w+=x[:,:,None]*dv[:,None,:]
        weights[row]+=grad[:,None]*y

    def policy(self,p,cost=1.):
        return soft(10*p-np.array([0.,cost,cost,cost]),.48)

    def terminal(self,locked):
        out=[]
        for move in (1,2):
            for cross in (0,1):
                first=np.full(self.n,move)
                p=self.estimate(first,(first==1)|(cross==1),(first==2)|(cross==1),np.full(self.n,locked))[0]
                out.append(self.policy(p)[:,[0,move,3-move,3]])
        return np.stack(out,axis=1)


def mixed(seed,show,condition="normal"):
    n=entry(seed)["alive"].shape[1]
    a=Neural(n,seed,show)
    rng=generator(seed,73)
    tail=[]
    blank=np.zeros(n,int)
    for block in range(2):
        for t,(kind,first,goal,u,_,flash,k) in enumerate(experience(seed,n,offset=4+block)):
            locked=rng.random(n)<.5
            if condition=="only_locked":
                locked[:]=True
            light,gate=act(kind,False,first)
            state=context(first,np.where(first==1,gate,light))
            # Make and irreversibly store the locked selection before the intervention.
            prior=a.forage(state,blank,k)
            record=a.estimate(first,light,gate,locked)
            query=sample(a.policy(record[0]),u)
            light2,gate2=act(kind,False,query)
            seen=np.where(query==3,flash<.5,np.where(query==1,gate2,light2))
            if condition=="swap":
                # Rewire only the usable readout: the blue button now shows the
                # other intervention's response and the other display flashes randomly.
                missing_light,missing_gate=act(kind,False,3-first)
                missing=np.where(first==1,missing_light,missing_gate)
                seen=np.where(~locked & (query==3),missing,seen)
                seen=np.where(~locked & (query==3-first),flash<.5,seen)
            if condition=="crossed":
                # During useful trials only, the two test keys trade outputs.
                # The physical test on the locked apparatus is never modified.
                partner=3-query
                lamp_back,open_back=act(kind,False,partner)
                second=np.where(partner==1,open_back,lamp_back)
                seen=np.where(~locked & ((query==1)|(query==2)),second,seen)
            memory=np.where(locked|(query==0),0,2*query-1+seen)
            slot=np.where(locked,prior,a.forage(state,memory,k))
            ate=slot==goal
            a.update(record,query,ate,t+block*NROUND)
            # Independent slot predictor. Its success feedback contains no type label.
            ix=a.r,state,memory,slot
            a.slots[ix]+=1
            a.hits[ix]+=ate
            if block and t>=NROUND-192:
                tail.append(np.stack((locked,ate,query>0),axis=1))
    return np.stack([a.terminal(x) for x in (False,True)],axis=1),np.stack(tail,axis=1)


def job(seed):
    result={}
    for k,show,condition in (("visible",True,"normal"),("hidden",False,"normal"),
                              ("swapped",True,"swap"),("isolated",True,"only_locked")):
        result[k],result[k+"_tail"]=mixed(seed,show,condition)
    assert np.array_equal(result["hidden"][:,0],result["hidden"][:,1])
    np.savez_compressed(OUT/f"net-{seed}.npz",**result)
    print(seed,flush=True)


def crossed(seed):
    x,y=mixed(seed,True,"crossed")
    np.savez_compressed(OUT/f"crossed-{seed}.npz",crossed=x,crossed_tail=y)
    print(seed,flush=True)


if __name__=="__main__":
    import sys
    with ProcessPoolExecutor(6) as pool:
        if "--crossed" not in sys.argv:
            list(pool.map(job,SEEDS))
        list(pool.map(crossed,SEEDS))
