"""A ten-minute option layer over the K1 yard. Predictions never see future events."""
from __future__ import annotations
import numpy as np
import sys
from pathlib import Path
from copy import deepcopy
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'continuity'))
from life import Life
from touch import Touch
from yard import X,Y,D,ARMS
DAY=144
SWITCH=(9,19)
NAMES='pos stone wood red blue act energy sleep_pressure stock_a stock_b tree_a tree_b gain guess_a guess_b alive'.split()
MODES=('gru','mean','last','blind','clock','nearsight','pressure','awake','private','forget','nodelay','instinct',
       'habit','brief','plan','full','table','pure','carry','steady','local','simple','neutral','gutless')
REMEMBER=('carry','steady','local','simple','neutral','gutless')
HABIT=('habit','brief','full','pure')+tuple(m for m in REMEMBER if m!='neutral')


def dist(a,b):
    return abs(X[a]-X[b])+abs(Y[a]-Y[b])


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))


@lru_cache()
def weights():
    with np.load(OUT/'diet.npz') as z:
        return {k:v.copy() for k,v in z.items()}


def linear(x,w,b):
    # Explicit per-row reduction keeps isolated and batch execution identical.
    return np.einsum('ij,kj->ik',x,w,optimize=False)+b


def recurrence(x,h):
    w=weights()
    u=linear(x,w['rnn.weight_ih_l0'],w['rnn.bias_ih_l0'])
    v=linear(h,w['rnn.weight_hh_l0'],w['rnn.bias_hh_l0'])
    a,b,c=np.split(u,3,axis=1)
    d,e,f=np.split(v,3,axis=1)
    z=sigmoid(b+e)
    return (1-z)*np.tanh(c+sigmoid(a+d)*f)+z*h


def readout(h):
    w=weights()
    return 36*sigmoid(linear(h,w['readout.weight'],w['readout.bias']))


def source(seed,arm,count=256):
    if seed==15311:
        return Life.load(ROOT.parent/'origin'/'results'/f'K1-{arm}-{seed}.npz')
    path=ROOT.parent/'continuity'/'results'/f'K1-{arm}-{seed}.npz'
    if path.exists():
        return Life.load(path)
    path=OUT/f'entry-{arm}-{seed}.npz'
    if path.exists():return Life.load(path)
    ids=np.random.default_rng([10039,seed]).choice(1024,count,replace=False)
    z=Life(seed,arm,ids,model='K1',mode='solo')
    z.run(43200)
    z.save(path)
    return z


def prior_moves(entry):
    """Replay K1 from hour 12. Learn which directions work from lived displacements."""
    if entry.seed==15311:
        p=Life.load(ROOT.parent/'origin'/'results'/f'J-{entry.arm}-{entry.seed}.npz')
        ptr={int(i):j for j,i in enumerate(p.ids)}
        p=p.select([ptr[int(i)] for i in entry.ids])
        p.yard.__class__=Touch
        p.model='K1'
        p.mode='solo'
        p.yard.memory=np.zeros((len(p.ids),3,5,4))
    else:
        p=Life(entry.seed,entry.arm,entry.ids,model='K1')
    memo=np.zeros((len(p.ids),4),int)
    for _ in range(1440):
        old=p.yard.pos.copy()
        a=p.run(30)[:,0,5]
        r=np.flatnonzero(a<4)
        np.testing.assert_array_equal(D[old[r],a[r]],p.yard.pos[r])
        memo[r,a[r]]+=1
    for k,v in vars(p.yard).items():np.testing.assert_array_equal(v,getattr(entry.yard,k))
    return memo


@lru_cache()
def future_weights(half=False):
    with np.load(OUT/('half-future.npz' if half else 'future.npz')) as z:
        return {k:v.copy() for k,v in z.items()}


@lru_cache()
def future_table():
    return np.load(OUT/'teacher.npy',mmap_mode='r')


def compare_future(tick,asleep,pressure,energy,guess,table=False,half=False):
    e=np.clip(energy,7,96)
    if table:
        output=future_table()[tick%DAY,asleep.astype(int),np.rint(pressure*50).astype(int),np.rint(e).astype(int)]
    else:
        angle=tick%DAY*np.pi*2/DAY
        x=np.column_stack((np.full_like(e,np.cos(angle)),np.full_like(e,np.sin(angle)),
                           asleep,pressure,e/96)).astype('f')
        w=future_weights(half)
        for i in (0,2,4,6):
            x=linear(x,w[str(i)+'.weight'],w[str(i)+'.bias'])
            if i!=6:x*=sigmoid(x)
        output=x
    # Interpolate the values for meals with different estimated effects.
    q=np.sinh(np.clip(output,-5,5))/6
    bins=np.array([0,4,12,20,28,36])
    j=np.minimum(4,np.maximum(0,np.searchsorted(bins,guess)-1))
    alpha=(guess-bins[j])/(bins[j+1]-bins[j])
    r=np.arange(len(e))[:,None]
    return q[:,0],q[r,1+j]*(1-alpha)+q[r,2+j]*alpha


class Days:
    def __init__(self,entry,mode='gru',shift=0,burn=1.0):
        assert entry.model=='K1' and entry.pending is None and mode in MODES
        self.y=deepcopy(entry.yard)
        self.ids=entry.ids.copy()
        self.seed,self.arm,self.mode=entry.seed,entry.arm,mode
        self.shift=shift
        self.tick=0
        self.burn=float(burn)
        self.retuned=False
        self.stride=1
        self.sleep_tau=4.2
        self.stop_cost=0.
        self.spent=np.zeros(len(self.ids))
        self.y.energy=self.y.energy.astype(float)
        self._date=None
        n=len(self.ids)
        self.alive=np.ones(n,bool)
        self.death=np.full(n,-1)
        self.s=np.full(n,.23)
        self.asleep=np.zeros(n,bool)
        self.stock=np.zeros((n,2),int)
        self.tree=np.tile([5,19],(n,1))
        # Unknown personal nutrition mapping is paired across childhood branches.
        self.first=np.array([np.random.default_rng([5561,self.seed,int(i)]).integers(2) for i in self.ids])
        self.brain=np.zeros((n,32),'f')
        self.belief=np.full((n,2),18.)
        self.count=np.zeros((n,2),int)
        self.local=np.zeros((n,2))
        self.seen=prior_moves(entry) if mode in REMEMBER else np.zeros((n,4),int)
        self.lastbite=np.full(n,-24)
        # Oldest slot matures at end of the current ten-minute interval.
        self.pending=np.full((n,2),-1)
        self.calories=np.zeros((n,2))
        self.expected=np.zeros((n,2))
        self.interval=np.zeros((n,2))
        self.spill=np.zeros(n)
        self.totalgain=np.zeros(n)
        self.startE=self.y.energy.copy()
        self.startAt=self.y.at.copy()
        self.sleep_onset=np.zeros(n,int)
        self.routine=np.zeros((n,3))

    def select(self,rows):
        rows=np.atleast_1d(rows)
        if not len(rows) or np.min(rows)<0 or len(np.unique(rows))!=len(rows):raise ValueError('bad indices')
        p=Days.__new__(Days)
        for name,v in vars(self).items():
            if name not in ('_random','y'):setattr(p,name,v[rows].copy() if isinstance(v,np.ndarray) else v)
        p.y=Touch.__new__(Touch)
        for name,v in vars(self.y).items():setattr(p.y,name,v[rows].copy())
        p.y.r=np.arange(len(rows))
        p._date=None
        return p

    def save(self,path):
        vals={k:v for k,v in vars(self).items() if k not in ('_random','_date','y')}
        vals.update({'yard_'+k:v for k,v in vars(self.y).items()})
        np.savez_compressed(path,version=1,**vals)

    @classmethod
    def load(cls,path):
        p=cls.__new__(cls)
        p.y=Touch.__new__(Touch)
        with np.load(path,allow_pickle=False) as z:
            if int(z['version'])!=1:raise ValueError('incompatible save')
            for k in z.files:
                v=z[k]
                if k.startswith('yard_'):setattr(p.y,k[5:],v)
                elif k!='version':setattr(p,k,v.item() if not v.ndim else v)
        if not hasattr(p,'burn'):
            p.burn=1.0
            p.spent=np.where(p.death<0,p.tick,p.death).astype(float)
        if not hasattr(p,'retuned'):
            p.retuned=False
            p.stride=1
        if not hasattr(p,'sleep_tau'):
            p.sleep_tau=4.2
            p.stop_cost=0.
        p.y.energy=p.y.energy.astype(float)
        p._date=None
        return p

    def draws(self):
        day,slot=divmod(self.tick,DAY)
        if day!=self._date:
            self._random=np.stack([np.random.default_rng([14120,self.seed,int(i),day]).random((DAY,8))
                                  for i in self.ids],axis=1)
            self._date=day
        return self._random[slot]

    def fertile(self):
        return self.first ^ int(SWITCH[0]<=self.tick//DAY<SWITCH[1])

    def orient(self):
        # A food route uses only move directions already tried in this life stage.
        p=self.y.pos[:,None]
        q=self.tree
        req=np.stack((X[q]<X[p],X[q]>X[p],Y[q]<Y[p],Y[q]>Y[p]),axis=2)
        available=(self.seen[:,None,:]>0)&req
        knows=np.all(~req|available,axis=2)
        return dist(p,q),knows,available

    def decide(self,draw):
        d,knows,available=self.orient()
        energy=self.y.energy
        # Counterfactual cost of waiting vs getting one portion. Compare after both plans
        # would have digested it. Waiting loses one unit every ten minutes.
        incoming=self.expected.sum(1) if self.mode not in ('forget','gutless') else np.zeros(len(energy))
        deficit=64-energy-incoming+8
        g=self.belief
        if self.mode in ('plan','full','table','pure')+REMEMBER:
            phase_tick=self.tick-(12 if self.mode in REMEMBER and self.mode!='carry' else 0)
            snooze,meal=compare_future(phase_tick,self.asleep,self.s,energy+incoming,g,self.mode=='table',self.retuned)
            # Farther alternatives cost time. At very low reserves the route is urgent.
            steps=(d+self.stride-1)//self.stride
            value=meal*.93**steps-.010*steps+(draw[:,:2]-.5)*.004
            value=np.where(knows&(self.stock>0),value,-100.)
            j=value.argmax(1)
            score=value[self.y.r,j]
            # Optional switching cost only while actually carrying. Stronger needs may win.
            score=score-self.stop_cost*(self.y.obj<0).any(1)
            nap=(snooze>0)&(snooze>score)
            seek=(score>0)&~nap
            eat=seek&(d[self.y.r,j]==0)
            walk=seek&~eat
            direction=(available[self.y.r,j]*draw[:,[2,3,5,6]]).argmax(1)
            action=np.where(nap,13,np.where(eat,11+j,np.where(walk,14+j,-1)))
            return np.where(self.alive,action,16),direction
        # Difference of quadratic costs, discounted by route length and travel cost.
        benefit=(deficit[:,None]**2-(deficit[:,None]-g)**2)/672
        food=benefit*.91**d-.060*d-.075+(draw[:,:2]-.5)*.075
        if self.mode=='clock':
            # Pursue the current best stocked fruit at fixed intervals.
            food=np.where((self.tick-self.lastbite>=24)[:,None],1+g/36-.03*d,-1.)
        if self.mode=='nearsight':knows=d==0
        if self.mode=='instinct':
            food=np.where((energy<45)[:,None],1-d*.08,-1.)
        food=np.where(knows&(self.stock>0),food,-100.)
        j=food.argmax(1)
        score=food[self.y.r,j]
        # Two-process sleep pressure and circadian modulation. Hysteresis is supplied.
        hour=(8+self.tick/6)%24
        phase=0. if self.mode=='pressure' else .135*np.cos((hour-15)*np.pi/12)
        limit=np.where(self.asleep,.21,.655)+phase
        sleep=(self.s-limit)*8+(draw[:,4]-.5)*.08
        if self.mode=='awake':sleep[:]=-100
        # Cost of waking early. Very large hunger can interrupt a sleep episode.
        score=score-np.where(self.asleep,.38,0.)
        nap=(sleep>0)&(sleep>score)
        seek=(score>0)&~nap
        reached=d[self.y.r,j]==0
        eat=seek&reached
        walk=seek&~reached
        direction=(available[self.y.r,j]*draw[:,[2,3,5,6]]).argmax(1)
        action=np.where(nap,13,np.where(eat,11+j,np.where(walk,14+j,-1)))
        return np.where(self.alive,action,16),direction

    def digest(self,ok,item,amount,lag):
        rows=np.flatnonzero(ok)
        if rows.size==0:return
        j=item[rows]
        idx=rows,j
        self.count[idx]+=1
        if self.mode=='last':
            self.belief[idx]=amount[rows]
        elif self.mode=='mean':
            self.belief[idx]+=(amount[rows]-self.belief[idx])/self.count[idx]
        elif self.mode in ('private','pure','local'):
            # Two-input sigmoid neuron per taste, initialized at zero. No pretraining.
            p=sigmoid(self.local[idx])
            self.local[idx]+=3.*(amount[rows]/36-p)
            self.belief[idx]=36*sigmoid(self.local[idx])
        elif self.mode not in ('blind','instinct','simple'):
            x=np.column_stack((j==0,j==1,amount[rows]/36,np.clip(lag[rows]/48,.05,1))).astype('f')
            self.brain[rows]=recurrence(x,self.brain[rows])
            self.belief[rows]=readout(self.brain[rows])

    def play(self,mask,draw):
        y=self.y
        # Run the original K1 step only on actors engaged in the yard.
        z=Touch.__new__(Touch)
        select=('pos','obj','bin','at','m','u','v','hist','memory')
        for key in select:setattr(z,key,getattr(y,key)[mask])
        z.r=np.arange(len(z.pos))
        u=draw[mask,:3].copy()
        if self.mode in HABIT:
            # Action repetition in this hand context. No preference at initialization.
            hand=(z.obj[:,0]<0).astype(int)+2*(z.obj[:,1]<0)
            idx=(y.r[mask],hand)
            old=self.routine[idx]
            # Subtract the habit bias from the random logit, keeping the K1 policy.
            u[:,0]=sigmoid(np.log(u[:,0]/(1-u[:,0]))-4.15*old)
        note=z.step(u)
        if self.mode in HABIT:
            rate=.20 if self.mode=='brief' else .012
            self.routine[idx]+=rate*((note[:,5]!=10)-.5-old)
        for key in select:
            if key!='at':getattr(y,key)[mask]=getattr(z,key)
        return note[:,5]

    def provision(self):
        return (self.tick-self.shift)%24==0 or self.tick==0

    def step(self):
        y=self.y
        alive=self.alive.copy()
        supply=alive & self.provision()
        self.stock[supply]=np.minimum(self.stock[supply]+1,3)
        if self.tick in (7*DAY,21*DAY):
            self.tree[alive]=self.tree[alive,::-1]
        if self.tick==14*DAY:
            y.bin[alive]=y.bin[alive,::-1]
        draw=self.draws()
        act,direction=self.decide(draw)
        guess=self.belief.copy()
        nap=act==13
        eating=(act==11)|(act==12)
        walking=(act==14)|(act==15)
        play=act==-1
        if play.any():
            act[play]=self.play(play,draw[:,5:8])
            moved=act<4
            self.seen[y.r[moved],act[moved]]+=1
        y.pos[walking]=D[y.pos[walking],direction[walking]]
        if self.stride>1 and walking.any():
            # Spend the rest of this walking option finishing the visible route.
            # Each primitive step is legal and was observed in K1. Eating is a separate choice.
            target=self.tree[y.r[walking],act[walking]-14]
            pos=y.pos[walking]
            for _ in range(self.stride-1):
                if (pos==target).all():break
                dest=D[pos]
                costs=dist(dest,target[:,None])
                costs[self.seen[walking]==0]=100
                pos=np.where(pos==target,pos,dest[np.arange(len(pos)),costs.argmin(1)])
            y.pos[walking]=pos
        j=np.where(eating,act-11,-1)
        self.stock[y.r[eating],j[eating]]-=1
        lag=self.tick-self.lastbite
        self.lastbite[eating]=self.tick
        y.diet+=eating
        edible=np.where(eating,np.where(j==self.fertile(),28.,4.),0.)
        perceived=np.where(eating,guess[y.r,j],0.)
        if self.mode=='nodelay':
            gain=edible
            self.digest(eating,j,edible,lag)
        else:
            gain=self.calories[:,0].copy()*alive
            self.digest(alive&(self.pending[:,0]>=0),self.pending[:,0],gain,self.interval[:,0])
            for queue,new in ((self.pending,j),(self.calories,edible),(self.expected,perceived),(self.interval,lag)):
                queue[alive,0]=queue[alive,1]
                queue[alive,1]=new[alive]
        self.sleep_onset+=nap&~self.asleep
        self.s[alive]=np.where(nap,self.s*np.exp(-1/(6*self.sleep_tau)),1-(1-self.s)*np.exp(-1/(6*16)))[alive]
        self.asleep[alive]=nap[alive]
        y.at+=600*alive
        use=np.minimum(y.energy+gain,self.burn*alive)
        self.spent+=use
        y.energy+=gain-use
        self.totalgain+=gain
        self.spill+=np.maximum(0,y.energy-96)
        y.energy=np.minimum(y.energy,96)
        self.alive&=y.energy>0
        self.death[alive&~self.alive]=self.tick+1
        self.tick+=1
        return np.column_stack((y.pos,y.obj,y.bin,act,y.energy,self.s*100,self.stock,self.tree,gain,guess,self.alive)).astype('f')

    def run(self,steps):
        trace=np.empty((len(self.ids),steps,len(NAMES)),np.float32)
        for i in range(steps):trace[:,i]=self.step()
        elapsed=np.where(self.death<0,self.tick,self.death)
        np.testing.assert_allclose(self.y.energy,self.startE+self.totalgain-self.spill-self.spent,atol=1e-7,rtol=0)
        np.testing.assert_array_equal(self.y.at,self.startAt+elapsed*600)
        assert (self.stock>=0).all() and np.isfinite(trace).all()
        return trace
