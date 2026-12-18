"""Causal stream predictor. Nothing here imports the world or reads its clock."""
import numpy as np

DECAY=.98
MIN_EVIDENCE=24
ERROR_LIMIT=4
HORIZON=2


def reliability(p):
    return np.clip((np.abs(2*p-1)-.34)/.40,0.,1.)


class Trace:
    """Personal delay bank. Each weight estimates E[earlier signal * current target]."""

    def __init__(self,n,limit=15,alarm=True,pairs=False,targets=(6,7)):
        self.n=n
        self.target=list(targets)
        self.limit=limit
        self.alarm=alarm
        self.pairs=pairs
        self.i,self.j=np.triu_indices(8,1)
        self.width=8+(len(self.i) if pairs else 0)
        nout=len(self.target)
        self.rows=np.arange(n)[:,None]
        self.ring=np.zeros((n,limit+1,self.width),np.float32)
        self.weight=np.zeros((n,nout,(limit-HORIZON+1)*self.width),np.float32)
        self.mass=np.zeros((n,nout),np.float32)
        self.error=self.mass.copy()
        self.queue=[np.zeros_like(self.mass) for _ in range(HORIZON)]

    def tick(self,senses):
        # At t settle the t-2 prediction against what was actually observed at t.
        y=senses[:,self.target]
        previous=self.queue.pop(0)
        hit=previous*y
        self.error=np.maximum(0,self.error+np.where(hit<-.55,1.,-.25))
        reset=(self.error>=ERROR_LIMIT)&self.alarm
        self.error[reset]=0
        self.mass[reset]=0
        self.weight[reset]=0
        self.ring[:,1:]=self.ring[:,:-1]
        self.ring[:,0,:8]=senses
        if self.pairs:
            self.ring[:,0,8:]=senses[:,self.i]*senses[:,self.j]
        past=self.ring[:,HORIZON:].reshape(self.n,-1)
        self.mass*=DECAY
        self.mass+=1
        self.weight*=DECAY
        self.weight+=past[:,None,:]*y[:,:,None]
        # The same lag for a target at t+2 points two frames closer to now.
        k=np.abs(self.weight).argmax(2)
        w=np.take_along_axis(self.weight,k[:,:,None],axis=2)[:,:,0]
        lag=k//self.width+HORIZON
        src=k%self.width
        value=self.ring[self.rows,lag-HORIZON,src]
        score=w/np.maximum(self.mass,MIN_EVIDENCE)
        guess=score*value
        self.queue.append(guess)
        return (1+guess)*.5,np.where(w==0,-1,src),lag,np.sign(w),reset


def observe(senses,**opts):
    """Cache only causal outputs, never accessed in the past by a decision."""
    agent=Trace(senses.shape[1],**opts)
    fields=("p","src","lag","sign","alarm")
    data={k:np.empty((*senses.shape[:2],len(agent.target)),dt) for k,dt in
          zip(fields,(np.float32,np.int8,np.int8,np.int8,bool))}
    for t,x in enumerate(senses):
        for name,arr in zip(fields,agent.tick(x)):
            data[name][t]=arr
    return data
