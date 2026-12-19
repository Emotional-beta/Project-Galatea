"""002-E. Free actions take time; no scalar payoff for the flowers or resolving them."""
import sys
import json
from concurrent.futures import ProcessPoolExecutor
from natural import (HERE, OUT as NAT, DAY, BOARD as G, Garden, grid, np,
                     PRIOR, NEW, OLD, initial, write_csv)

CFG=json.loads((HERE/'config.json').read_text())
OUT=HERE/'results'
RAW=OUT/'bench'
SEEDS=PRIOR+NEW
GROUPS={'old':OLD, **{str(x):(x,) for x in SEEDS if x not in OLD}}
BASE=79*DAY
T=CFG['days']*DAY
PROFILES=('standard','small','flex')
SITES=np.array([G.index[-9,-9],G.index[9,9]])
LOC=np.full(len(G.X),-1)
for j,s in enumerate(SITES):
    LOC[np.r_[s,G.D[s]]]=j


def stream(p,tag):
    return np.stack([np.random.default_rng([CFG['rng'],p.seed,int(i),tag]).random(T)
                     for i in p.ids])


def sensory(y,r):
    # 001-Q's estimate for the two possible movement histories.
    h=np.tanh(np.matmul(np.array([[1,1,1,-1],[1,1,1,1]]),y.m[r,:4])+y.m[r,None,4])
    logits=np.einsum('nkj,nj->nk',h,y.v[r,:8])+y.v[r,8,None]
    return 1/(1+np.exp(-logits))-.5


class Bench(Garden):
    def decide(self,draw):
        a,d=super().decide(draw)
        t=self.tick-BASE
        here=LOC[self.y.pos]
        self.station=here
        self.can=(here>=0)&(self.y.obj>=0).all(1)
        # Nearby original objects have their own hand actions; retain priority.
        r=np.flatnonzero(self.can)
        if len(r):
            q=self.y.obj[r]
            p=self.y.pos[r,None]
            self.can[r]&=((abs(G.X[q]-G.X[p])+abs(G.Y[q]-G.Y[p]))>1).all(1)
        self.opportunity[:,t]=self.can&(a<0)
        self.extra=np.zeros(len(a),bool)
        if self.flex and t:
            conflict=self.boundary & self.can & self.pending_flower & ~self.asleep & (a>=11)&(a<=15)
            self.conflict[conflict,t]=a[conflict]
            self.extra=conflict & (self.draw[:,t]<self.share)
            a[self.extra]=-1
        self.pending_flower.fill(False)
        return a,d

    def play(self,mask,draw):
        t=self.tick-BASE
        y=self.y
        act=np.full(len(mask),10)
        normal=mask&~self.extra
        eligible=normal&self.can
        possible=eligible&(self.draw[:,t]<self.share)
        r=np.flatnonzero(possible)
        # Query the unmodified play kernel. Restore the local gesture state if
        # the offered manipulation takes the place of a step. Habit stays active.
        fields=('pos','hist','memory','u','v','m')
        saved={k:getattr(y,k)[r].copy() for k in fields} if len(r) else {}
        if normal.any():
            act[normal]=super().play(normal,draw)
        pulse=eligible&(act<4)
        self.pulse[:,t]=pulse
        if len(r):
            use=pulse[r]
            for k,v in saved.items():
                getattr(y,k)[r[use]]=v[use]
        if self.extra.any():
            self.routine[self.extra,0]+=.012*(.5-self.routine[self.extra,0])
        rows=np.flatnonzero((possible&pulse)|self.extra)
        if len(rows):
            self.hand[rows,t]=self.station[rows]
            self.effects[rows,t]=sensory(y,rows)
            act[rows]=10
            if self.flex:
                # Equal allocation for the boundary assay. A delayed action can
                # only finish the next step on the same side, once.
                side=(self.side_draw[rows,t]>=.5).astype(int)
                side=np.where(self.extra[rows],self.last_side[rows],side)
                self.last_side[rows]=side
                self.chosen[rows,t]=side
                idx=rows,self.station[rows],side
                self.progress[idx]=(self.progress[idx]+1)%CFG['steps']
                self.pending_flower[rows]=(~self.extra[rows])&(self.progress[idx]!=0)
        return act[mask]


def run(pair):
    seed,arm=pair
    key=f'{arm}-{seed}.npz'
    p=initial(seed,arm)
    p.__class__=Bench
    p.expand(CFG['width'])
    n=len(p.ids)
    p.draw=stream(p,1)
    p.side_draw=stream(p,2)
    p.pending_flower=np.zeros(n,bool)
    p.progress=np.zeros((n,2,2),int)
    p.last_side=np.zeros(n,int)
    p.hand=np.full((n,T),-1,'i1')
    p.chosen=p.hand.copy()
    p.conflict=p.hand.copy()
    p.effects=np.zeros((n,T,2),'f')
    p.opportunity=np.zeros((n,T),bool)
    p.pulse=np.zeros((n,T),bool)
    # Three separate worlds per identity run on the same body clock.
    for obj in (p,p.y):
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                setattr(obj,k,np.tile(v,(3,)+(1,)*(v.ndim-1)))
    p.y.r=np.arange(3*n)
    p.share=np.repeat([CFG['share'],CFG['small_share'],CFG['share']],n)
    p.flex=True
    # Mark just the 3rd copy as eligible to move a body action by one slot.
    p.boundary=p.y.r>=2*n
    start=p.y.pos[:n].copy()
    z=p.run(T)
    assert p.alive.all() and (z[:,:,6]>0).all()
    assert (p.tick,p.width)==(86*DAY,45)
    def shape(v):
        return v.reshape(3,n,*v.shape[1:])
    a=shape(z[...,5])
    hand=shape(p.hand)
    assert ((hand<0)|(a==10)).all()
    assert not (shape(p.conflict)[:2]>=0).any()
    assert ((hand[:2]<0)|shape(p.pulse)[:2]).all()
    extra=(shape(p.conflict)[2]>=0)&(hand[2]>=0)
    assert not (extra[:,1:]&extra[:,:-1]).any()
    assert (hand[2,:,:-1][extra[:,1:]]==hand[2,:,1:][extra[:,1:]]).all()
    with np.load(NAT/f'life-{key}') as f:
        np.testing.assert_array_equal(f['ids'],p.ids[:n])
        plain=f['trace']
        for j in range(3):
            before=(hand[j]>=0).cumsum(1)==0
            np.testing.assert_array_equal(plain[before],shape(z)[j][before])
    RAW.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RAW/key,ids=p.ids[:n],start=start,trace=shape(z),hand=hand,
                        pulse=shape(p.pulse),opportunity=shape(p.opportunity),effects=shape(p.effects),
                        conflict=shape(p.conflict)[2],chosen=shape(p.chosen)[2],
                        draw=p.draw[:n],side=p.side_draw[:n])
    print(arm,seed,n,(hand>=0).sum((1,2)),extra.sum(),flush=True)


if __name__=='__main__':
    jobs=[(s,a) for s in (list(map(int,sys.argv[1:])) or SEEDS) for a in CFG['arms']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,jobs))
