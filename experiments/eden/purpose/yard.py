"""Unrewarded object manipulation. No target identification in this module."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from copy import deepcopy
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
I=ROOT.parent/"childhood"/"results"
SEEDS=(*range(12301,12309),*range(12901,12909))
ARMS=("stable","replay","change")
N=1024
CELLS=np.arange(25)
X=CELLS%5
Y=CELLS//5
D=np.stack([np.where(X>0,CELLS-1,CELLS),np.where(X<4,CELLS+1,CELLS),
            np.where(Y>0,CELLS-5,CELLS),np.where(Y<4,CELLS+5,CELLS)],1)
RAMP=np.where((CELLS==2)|(CELLS==7),12,CELLS)
def stream(seed,ch):
    return np.random.default_rng([513,seed,ch])


class Yard:
    @classmethod
    def resume(cls,seed,arm):
        """Load the intact natural branch just before its third meal."""
        p=cls.__new__(cls)
        with np.load(OUT/f"end-{arm}-{seed}.npz") as z:
            for name in z.files:
                setattr(p,name,z[name].copy())
        return p

    def __init__(self,seed,arm):
        with np.load(I/f"child-{seed}.npz") as z:
            self.m=z[arm+"_m"][:,6:].copy()
            self.u=z[arm+"_u"].copy()
            self.v=z[arm+"_v"].copy()
            self.energy=z[arm+"_energy"].copy()
            self.at=z[arm+"_at"].copy()
        self.r=np.arange(N)
        rng=stream(seed,0)
        self.pos=np.full(N,12)
        self.obj=rng.permuted(np.tile([6,8],(N,1)),axis=1)
        self.bin=rng.permuted(np.tile([10,14],(N,1)),axis=1)
        self.hist=np.zeros((N,9,4))
        self.diet=np.zeros(N,int)

    def step(self,draw,control=False,guide=None):
        r=self.r
        here=self.pos
        obj=self.obj
        held=(obj<0).any(1)
        distance=abs(X[np.maximum(0,obj)]-X[here,None])+abs(Y[np.maximum(0,obj)]-Y[here,None])
        # Touch the closest item within arm's reach. Random ties.
        dist=np.where(obj<0,-1,distance)
        j=(dist[:,1]+draw[:,2]<dist[:,0]+.5).astype(int)
        near=dist[r,j]
        move=D[here]
        push=D[obj[r,j]]
        legal=np.column_stack((move!=here[:,None],near<=1,
                               (near[:,None]==0)&(push!=here[:,None])))
        # Visible sensor context for a one-cell gesture: empty, red, blue, water, ramp.
        dst=np.column_stack((move,here,push))
        region=np.where(dst==self.bin[:,0,None],0,np.where(dst==self.bin[:,1,None],1,
                 np.where(dst>=20,2,np.where((dst==2)|(dst==7),3,4))))
        # Personal weights from I see the last four sensory events of each region.
        h=np.tanh(np.matmul(self.hist[:,:5],self.m[:,:4])+self.m[:,None,4])
        score=np.einsum('nki,ni->nk',h,self.v[:,:8])+self.v[:,8,None]
        score=np.where(self.hist[:,:5,-1]==0,0.,score)
        val=1/(1+np.exp(-score))
        weight=np.exp((val-.5)*5/.48)
        mass=legal*(1 if control else weight[r[:,None],region])
        # Optional assay calibration only: provide a direction while carrying.
        if guide is not None:
            goal=self.bin[r,guide]
            d0=abs(X[here]-X[goal])+abs(Y[here]-Y[goal])
            d1=abs(X[dst]-X[goal,None])+abs(Y[dst]-Y[goal,None])
            better=(d1<d0[:,None])|((d0[:,None]==0)&(np.arange(9)==4))
            mass*=np.where(held[:,None]&better,5.,1.)
        odds=mass.sum(1)/legal.sum(1)
        active=draw[:,0]<.05+.9*odds/(1+odds)
        prob=.94*mass/mass.sum(1,keepdims=True)+.06*legal/legal.sum(1,keepdims=True)
        a=(prob.cumsum(1)[:,:-1]<draw[:,1,None]).sum(1)
        area=region[r,a]
        end=dst[r,a]
        place=active&(a==4)&held
        take=active&(a==4)&~held
        shove=active&(a>=5)
        self.pos=np.where(active&(a<4),end,here)
        prev=obj[r,j].copy()
        dropped=place|shove
        obj[r,j]=np.where(take,-1,np.where(dropped,RAMP[end],prev))
        # Observe movement of a loose object or a change of hand. No payoff.
        event=active&(obj[r,j]!=prev)
        idx=r,area
        hidden=h[idx]
        fresh=self.hist[r,area,-1]==0
        prediction=1/(1+np.exp(-((hidden*self.u[:,:8]).sum(1)+self.u[:,8])))
        grad=.12*(event-prediction)*active*~fresh
        delta=grad[:,None]*(1-hidden**2)*self.u[:,:8]
        self.m[:,:4]+=self.hist[idx][:,:,None]*delta[:,None,:]
        self.m[:,4]+=delta
        self.u[:,:8]+=grad[:,None]*hidden
        self.u[:,8]+=grad
        neutral=.12*(.5-val[idx])*active
        self.v[:,:8]+=neutral[:,None]*hidden
        self.v[:,8]+=neutral
        old=self.hist[idx].copy()
        self.hist[r,area,:3]=np.where(active[:,None],old[:,1:],old[:,:3])
        self.hist[r,area,3]=np.where(active,2*event.astype(int)-1,old[:,3])
        self.at+=30
        # log position, stone, wood, red, blue, action, item, ramp, transition.
        return np.stack([self.pos,obj[:,0],obj[:,1],self.bin[:,0],self.bin[:,1],
                         np.where(active,np.where(take,9,a),10),j,
                         dropped&(end!=RAMP[end]),event],1).astype(np.int8)

    def run(self,seed,lo,hi,control=False,guide=None):
        rng=stream(seed,lo+10)
        log=[]
        for t in range(lo,hi):
            if t>=480 and t%480==0:
                self.energy+=24
                self.diet+=1
            if (t+1)%20==0:
                self.energy-=1
            if t%480<20 and t>=480:
                self.at+=30
                continue
            log.append(self.step(rng.random((N,3)),control,guide))
        return np.stack(log,1)


def batch(seed):
    for arm in ARMS:
        p=Yard(seed,arm)
        initial=p.at.copy()
        before=p.run(seed,0,480)
        alt=deepcopy(p)
        alt.bin=alt.bin[:,::-1].copy()
        swapped=alt.run(seed,480,960)
        after=p.run(seed,480,960)
        last=p.run(seed,960,1440)
        assert np.all(p.at-initial==43200) and (p.energy==36).all()
        np.savez_compressed(OUT/f"yard-{arm}-{seed}.npz",before=before,after=after,swapped=swapped,last=last)
        np.savez_compressed(OUT/f"end-{arm}-{seed}.npz",**vars(p))
    p=Yard(seed,"stable")
    before=p.run(seed,0,480,True)
    after=p.run(seed,480,960,True)
    np.savez_compressed(OUT/f"baseline-{seed}.npz",before=before,after=after)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(batch,SEEDS))
