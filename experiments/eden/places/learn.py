"""002-B. Equal visits: cue A+, B+, AX-, Y-. Conditioning and actual body time."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tomorrow'))
from garden import Garden, OUT as OLD, DAY, grid, np, write_csv

CFG=json.loads((HERE/'config.json').read_text())
ROOT=HERE/'results'
OUT=ROOT/'training'
G=grid(21)
LOSS=CFG['body']['extra_loss']
ALPHA=CFG['learning_rate']
CYCLES=CFG['cycles']
RNG=CFG['rng']


def distance(a,b):
    return abs(G.X[a]-G.X[b])+abs(G.Y[a]-G.Y[b])


def step_to(pos,goal,u):
    """One legal step per free slot. Randomly break ties on shortest paths."""
    dest=G.D[pos]
    d=distance(dest,goal[:,None])
    legal=(dest!=pos[:,None])&(d==d.min(1)[:,None])
    v=legal.cumsum(1)
    return (v<=u[:,None]*v[:,-1:]).sum(1)


def layout(p):
    sign=2*p.fertile().astype(int)-1
    points=np.array([[G.index[5*k,9*k],G.index[9*k,5*k],G.index[5*k,5*k]]
                     for k in sign])
    assert (distance(points[:,0,None],p.tree)==distance(points[:,1,None],p.tree)).all()
    assert (distance(points[:,:2],points[:,2,None])==4).all()
    return points


def update(w, feature, loss):
    # Simultaneous delta rule: no labels for 'safe' or 'favourite'.
    prediction=(w*feature).sum(-1)
    return w+ALPHA*(loss-prediction)[...,None]*feature


def predictions(w):
    # New compound B + place. Independent B was only observed outside both.
    return np.clip(w[...,1,None]+w[...,2:],0,LOSS)


def order_for(seed,ids):
    # Outside weather and the two visited sites are each sampled once per block.
    output=[]
    for i in ids:
        r=np.random.default_rng([RNG,seed,int(i)])
        output.append([np.r_[r.permutation([0,1]), r.permutation([2,3])] for _ in range(CYCLES)])
    return np.array(output).reshape(len(ids),-1)


def learn_event(weights,code):
    # Pair 0 hears A at site 0; pair 1 at site 1. Both receive identical bodily outcomes.
    n=len(code)
    features=np.zeros((n,2,4))
    for j in (0,1):
        features[:,j,0]=(code==0)|(code==j+2)
        features[:,j,1]=code==1
        features[:,j,2]=code==2
        features[:,j,3]=code==3
    hit=(code<2)*LOSS
    return update(weights,features,hit[:,None]),hit


class Lesson(Garden):
    def play(self,mask,draw):
        training=mask & (self.done<self.order.shape[1])
        normal=mask & ~training
        a=np.full(len(mask),10)
        if normal.any():
            a[normal]=super().play(normal,draw)
        rows=np.flatnonzero(training)
        event=self.order[rows,self.done[rows]]
        target=self.sites[rows,np.where(event<2,2,event-2)]
        there=self.y.pos[rows]==target
        self.event[rows[there]]=event[there]
        movers=rows[~there]
        direction=step_to(self.y.pos[movers],target[~there],draw[movers,0])
        self.y.pos[movers]=G.D[self.y.pos[movers],direction]
        a[movers]=direction
        return a[mask]

    def step(self):
        self.event.fill(-1)
        trace=super().step()
        r=np.flatnonzero(self.event>=0)
        if len(r):
            ix=r,self.done[r]
            code=self.event[r]
            w,hit=learn_event(self.weights[r],code)
            self.weights[r]=w
            self.event_tick[ix]=self.tick-1
            self.event_pos[ix]=self.y.pos[r]
            self.cost[ix]=hit
            self.y.energy[r]-=hit
            self.spent[r]+=hit
            assert (self.y.energy[r]>0).all()
            trace[:,6]=self.y.energy
            self.done[r]+=1
            self.history[r,self.done[r]]=w
        return trace


def train(seed,arm,save=True):
    key=f'{arm}-{seed}.npz'
    source=ROOT/'birth' if seed==26227 else OLD
    p=Lesson.load(source/f'end-{key}')
    assert (p.tick,p.width,p.burn)==(51*DAY,21,.5)
    n=len(p.ids)
    p.sites=layout(p)
    p.order=order_for(seed,p.ids)
    p.done=np.zeros(n,int)
    p.event=np.full(n,-1)
    p.weights=np.zeros((n,2,4))
    p.history=np.zeros((n,4*CYCLES+1,2,4))
    p.cost=np.zeros_like(p.order,dtype=float)
    p.event_tick=np.full_like(p.order,-1)
    p.event_pos=p.event_tick.copy()
    trace=p.run(CFG['guided_days']*DAY)
    # Check matched exposure by coordinate and the time of each outcome.
    for k in range(4):
        used=(p.order==k)&(p.event_tick>=0)
        expected=np.broadcast_to(p.sites[:,[2 if k<2 else k-2]],p.order.shape)
        assert np.array_equal(p.event_pos[used],expected[used])
    assert np.array_equal(p.cost,LOSS*((p.order<2)&(p.event_tick>=0)))
    if save:
        OUT.mkdir(exist_ok=True,parents=True)
        p.save(OUT/f'end-{key}')
        np.savez_compressed(OUT/f'life-{key}',ids=p.ids,trace=trace)
    return p,trace


def cases(seeds):
    return [(s,a) for s in seeds for a in CFG['arms']]


def run(pair):
    seed,arm=pair
    p,z=train(seed,arm)
    print(seed,arm,'complete',int((p.done==4*CYCLES).sum()),len(p.ids),
          'energy floor',z[:,:,6].min(),flush=True)


if __name__=='__main__':
    seeds=list(map(int,sys.argv[1:] or CFG['seeds']))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,cases(seeds)))
