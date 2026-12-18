"""Learn which fruit patterns, if any, predict movement of a door.

Batch dimension = different minds. All parameters and Adam moments are personal.
Pooling windows and merging identical lag vectors only compress the replay loss.
"""
from itertools import product
import numpy as np
import torch
from cohort import rng,d

torch.set_num_threads(1)
WINDOW=np.array(list(product((-1.,1.),repeat=3)),np.float32)
LAGS=np.array([(0.,)*(4-k)+p for k in range(1,5) for p in product((-1.,1.),repeat=k)],np.float32)
STEPS=100


def frequencies(fruit):
    w=np.lib.stride_tricks.sliding_window_view(fruit,3,axis=-1)
    code=w[...,0]*4+w[...,1]*2+w[...,2]
    return np.stack([(code==j).mean(-1) for j in range(8)],axis=-1).astype(np.float32)


def outcomes(door):
    n,k,t=door.shape
    q=np.arange(1,t)
    code=np.zeros_like(door,dtype=int)
    for i in range(1,t):
        code[:,:,i]=2*code[:,:,i-1]%16+door[:,:,i-1]
    order=code[:,:,1:]+(2**np.minimum(q,4)-2)
    idx=(np.arange(n*k).reshape(n,k,1)*len(LAGS)+order).ravel()
    def aggregate(weights):
        return np.bincount(idx,weights=weights,minlength=n*k*len(LAGS)).reshape(n,k,-1).astype(np.float32)/(k*(t-1))
    return aggregate(None),aggregate(door[:,:,1:].ravel())


def initial(seed,n,channels=1):
    random=rng(seed,6)
    def w(a,b,scale):
        return random.normal(0.,scale,(n,a,b)).astype(np.float32)
    return [w(4,6,.7),w(6*channels+5,8,.32),w(9,1,.25)]


def fit(weights,fruit,door,steps=STEPS,record=None):
    # Local 3-input convolution, tanh, temporal mean, then one hidden layer.
    c,m,v=[torch.tensor(w,requires_grad=True) for w in weights]
    opt=torch.optim.Adam([c,m,v],lr=.045,foreach=False)
    n,k=door.shape[:2]
    freq=torch.from_numpy(frequencies(fruit)).reshape(n,-1,8)
    count,hit=map(torch.from_numpy,outcomes(door))
    win=torch.tensor(WINDOW)
    hist=torch.tensor(LAGS)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        z=freq.bmm(torch.tanh(win@c[:,:3]+c[:,3:])).reshape(n,k,-1)
        context=z.bmm(m[:,:-5])+m[:,-1:]
        last=hist@m[:,-5:-1]
        hidden=torch.tanh(context[:,:,None,:]+last[:,None,:,:])
        logit=hidden.flatten(1,2).bmm(v[:,:8]).reshape_as(count)+v[:,8:]
        loss=(count*torch.nn.functional.softplus(logit)-hit*logit).sum()
        loss.backward()
        opt.step()
        if record is not None:
            record(step+1,[w.detach().numpy() for w in (c,m,v)])
    return [w.detach().numpy().copy() for w in (c,m,v)]


class Association:
    """One personal fruit memory. At test, continue updating the door readout online."""
    def __init__(self,weights,fruit):
        c,m,v=weights
        filters=np.tanh(WINDOW@c[:,:3]+c[:,3:])
        self.z=np.einsum("n...i,nij->n...j",frequencies(fruit),filters).reshape(len(fruit),-1).astype(float)
        self.m=m.astype(float)
        self.u=v[:,:,0].astype(float)
        n=len(fruit)
        self.hist=np.zeros((n,2,4))
        self.r=np.arange(n)

    def predict(self,item):
        x=np.column_stack((self.z,self.hist[self.r,item],np.ones(len(item))))
        h=np.tanh(np.einsum("ni,nij->nj",x,self.m))
        q=d.sigmoid((h*self.u[:,:8]).sum(1)+self.u[:,8])
        q[x[:,-2]==0]=.5  # no previous observation for this particular door
        return q,x,h

    def values(self):
        return np.stack([self.predict(np.full(len(self.r),j))[0] for j in range(2)],1)

    def see(self,item,opened,live):
        q,x,h=self.predict(item)
        # No trained blank-history output. The first opening initializes short memory.
        step=.12*(opened-q)*live*(x[:,-2]!=0)
        grad=step[:,None]*(1-h*h)*self.u[:,:8]
        self.u[:,:8]+=step[:,None]*h
        self.u[:,8]+=step
        self.m+=x[:,:,None]*grad[:,None,:]
        j=(self.r[live],item[live])
        before=self.hist[j]
        before[:,:3]=before[:,1:]
        before[:,3]=np.where(opened[live],1.,-1.)
        self.hist[j]=before
