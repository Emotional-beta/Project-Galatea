"""002-G. The only coupling from a garden into learning is local perception."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'meadow'))
import meadow as f
from meadow import DAY, Meadow, grid, habitat, np, key, write_csv
from garden import bind
import recall

CFG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
OUT = HERE/'results'
RAW = OUT/'life'
D0 = CFG['day_zero']
BASE = D0*DAY
PERIOD = CFG['segment']
BLOCK = PERIOD*DAY
GROUPS = {'old':CFG['main'], **{str(s):[s] for s in CFG['replication']+[CFG['new'],CFG['example']]}}
SEEDS = sum(GROUPS.values(),[])
G = grid(max(CFG['widths']))
LOOK = np.full(len(G.X),-1,'i1')
for j,(x,y) in enumerate(f.CFG['centers']):
    close = (abs(G.X-x)+abs(G.Y-y)<=CFG['radius'])
    assert (LOOK[close]==-1).all()
    LOOK[close]=j
assert np.all(LOOK[:len(f.PATCH)][f.PATCH>=0]==f.PATCH[f.PATCH>=0])
assert CFG['history']==recall.LAGS


@lru_cache(None)
def gestures(width):
    # All four sites remain inside the old map. The K1 sensor table needs
    # blank entries on new ground. Leave 002-F constants and code untouched.
    g=grid(width)
    extra=len(g.X)-len(f.PATCH)
    patch=np.pad(f.PATCH,(0,extra),constant_values=-1)
    reach=np.pad(f.REACH,((0,extra),(0,0)),constant_values=-1)
    return bind(Meadow.play,G=g,PATCH=patch,REACH=reach)


def rng(s,i,stream):
    return np.random.default_rng([CFG['seed'],int(s),int(i),int(stream)])


def initial(s,a):
    source = OUT/'birth' if s==CFG['new'] else f.RAW
    p = Grove.load(source/f'end114-{key(s,a)}')
    assert (p.tick,p.width,p.burn,p.mode)==(BASE,61,.5,'steady')
    p.expand(CFG['widths'][0])
    n=len(p.ids)
    # World fields are inaccessible to recall.py. The two mechanisms are
    # independent of the old layout, motor stream, and childhood arm.
    p.release = np.array([rng(s,i,0).integers(4) for i in p.ids],'i1')
    p.delay = np.array([rng(s,i,1).choice(CFG['delays']) for i in p.ids],'i1')
    p.queue = np.zeros((n,4,max(CFG['delays'])),'u1')
    recall.init(p,n)
    return p


class Grove(Meadow):
    def play(self,mask,draw):
        return gestures(self.width)(self,mask,draw)

    def dawn(self):
        day=self.tick//DAY-D0
        if day==CFG['days']//2:
            self.expand(CFG['widths'][1])
        n=len(self.ids)
        self.gust=np.stack([rng(self.seed,i,day+2).random(4)<CFG['flurry'] for i in self.ids])
        self.wild=self.queue[:,:,0].copy()
        self.shaken=np.zeros((n,4),'u1')
        self.sight=np.full((n,4),-1,'i2')
        self.record=np.zeros((n,4,7),'u1')
        self.record[:,:,4:]=2
        self.first_touch=np.full((n,4,4),-1,'i2')
        self.forecast=np.full((n,4,2),np.nan)
        self.drop=np.full_like(self.forecast,np.nan)
        self.pick=np.full((n,4,2),-1,'i1')
        # Predictions are computed from yesterday's mind only. No access to
        # today's environment. They can be evaluated only on an actual sighting.
        rows=np.arange(n).repeat(4)
        past=self.recent.reshape(len(rows),recall.LAGS,7)
        for c in range(2):
            prob,drop,pick=recall.read(self,rows,past,c)
            self.forecast[:,:,c]=prob.reshape(n,4)
            self.drop[:,:,c]=drop.reshape(n,4)
            self.pick[:,:,c]=pick.reshape(n,4)

    def decide(self,draw):
        act,direction=super().decide(draw)
        j=LOOK[self.y.pos]
        see=(j>=0)&(act!=13)&self.alive&(self.sight[self.y.r,j]<0)
        r=np.flatnonzero(see)
        if len(r):
            site=j[r]
            self.sight[r,site]=self.tick%DAY
            self.record[r,site,4]=self.gust[r,site]
            self.record[r,site,5]=self.estate[r,site,0]%10==4
            self.record[r,site,6]=self.wild[r,site]
        return act,direction

    def step(self):
        slot=self.tick%DAY
        if slot==0:
            self.dawn()
        self.record_start=self.tick
        self.log=np.full((len(self.ids),1,5),-1,'i1')
        z=super().step()
        self.latest=self.log[:,0]
        del self.log,self.record_start
        acted=np.flatnonzero(self.latest[:,3]>=0)
        if len(acted):
            j=self.latest[acted,0]
            k=self.latest[acted,3]
            # A mechanical effect and a separate, ordinary motor record.
            self.shaken[acted,j]|=(self.release[acted]==k)
            self.record[acted,j,k]=1
            is_first=self.first_touch[acted,j,k]<0
            self.first_touch[acted[is_first],j[is_first],k[is_first]]=slot
        if slot==DAY-1:
            seen=self.sight>=0
            assert (seen|~self.record[:,:,:4].any(2)).all()
            recall.close_day(self,seen,self.record,self.first_touch)
            self.queue[:,:,:-1]=self.queue[:,:,1:].copy()
            self.queue[:,:,-1]=0
            self.queue[self.y.r,:,self.delay-1]=self.gust|self.shaken
        return z


DAILY=['gust','wild','sight','first_touch','forecast','drop','pick']
def record(p,b):
    n=len(p.ids)
    assert p.tick==BASE+(b-1)*BLOCK
    token=key(p.seed,p.arm)
    start=p.y.pos.copy()
    initial_state=p.estate.copy()
    z=np.empty((n,BLOCK,16),'f4')
    note=np.empty((n,BLOCK,5),'i1')
    state=np.empty((n,BLOCK,4,4),'u1')
    counts={name:[] for name in DAILY+['visible','finger']}
    for t in range(BLOCK):
        if t%DAY==0:
            counts['finger'].append(p.finger.astype('i1'))
        z[:,t]=p.step()
        state[:,t]=p.estate
        note[:,t]=p.latest
        if t%DAY==DAY-1:
            for name in DAILY:
                counts[name].append(getattr(p,name))
            counts['visible'].append(p.record[:,:,4:])
    assert p.alive.all() and (z[...,6]>0).all()
    np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent,rtol=0,atol=1e-7)
    np.testing.assert_array_equal(p.y.at,p.startAt+p.tick*600)
    np.savez_compressed(RAW/f'part{b}-{token}',ids=p.ids,layout=p.layout,release=p.release,
                        delay=p.delay,start=start,initial_state=initial_state,trace=z,note=note,
                        state=state,**{k:np.stack(v,axis=1) for k,v in counts.items()})
    p.save(RAW/f'end{p.tick//DAY}-{token}')


def run(job):
    s,a=job
    stamp=perf_counter()
    p=initial(s,a)
    for b in range(1,CFG['days']//PERIOD+1):
        record(p,b)
        print(s,a,p.tick//DAY,len(p.ids),int(p.exposures.sum()),round(perf_counter()-stamp,1),flush=True)


if __name__=='__main__':
    RAW.mkdir(parents=True,exist_ok=True)
    seeds=list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=9) as pool:
        list(pool.map(run,[(s,a) for s in seeds for a in CFG['arms']]))
