"""002-C. Execute each possible itinerary once, sharing body history and draws."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'places'))
from learn import Garden, np, grid, DAY, ROOT, write_csv, predictions

CFG=json.loads((HERE/'config.json').read_text())
OUT=HERE/'results'
RAW=OUT/'trails'
G=grid(CFG['width'])
K=CFG['window']
GROUPS={'old':CFG['old'], **{str(s):[s] for s in CFG['retests']+[CFG['fresh'],CFG['example']]}}
SEEDS=sum(GROUPS.values(),[])
# A trial id is 0 for the inner walk or 1+3*side+destination.
# Destination 0/1 = one of the two historical patches, 2 = exposed fallback.
def walks():
    back=[(8,9),(7,9),(7,8),(7,7)]
    inner=back+[(8,7),(9,7),(9,8),(9,9)]+back
    tails=[[(8,9),(7,9),(6,9),(5,9)],[(9,8),(9,7),(9,6),(9,5)],back]
    wings=[[(9+d,9) if j==0 else (9,9+d) for d in (1,2,3,4,3,2,1,0)] for j in range(2)]
    return np.array([[[[G.index[s*x,s*y] for x,y in wings[f]+w] for w in
                [inner]+[a+b for a in wings for b in tails]] for f in range(2)] for s in (-1,1)])

PATHS=walks()

def source(seed,history):
    return (OUT/'birth' if seed==CFG['fresh'] else ROOT)/history

def rng(seed,i,stream):
    return np.random.default_rng([CFG['seed'],seed,int(i),stream])

def history_rows(p,src,key):
    # No look-ahead beyond the completed seven-day history.
    with np.load(src/f'life-{key}') as data:
        z=data['trace']
        np.testing.assert_array_equal(p.ids,data['ids'])
    start=src.parent if p.seed==CFG['fresh'] else (ROOT/'birth' if p.seed==26227 else HERE.parent/'tomorrow/results/garden')
    with np.load(start/f'end-{key}') as data:
        initial=data['yard_pos']
        np.testing.assert_array_equal(p.ids,data['ids'])
    span=CFG['outcome_steps']
    for i,t,x in zip(p.ids,z,initial):
        pos=t[:,0].astype(int)
        first=np.unique(np.r_[x,pos],return_index=True)[1]
        fresh=np.isin(np.arange(1,len(t)+1),first)
        use=np.flatnonzero((t[:,5]<4)&(np.arange(len(t))+span<=len(t)))
        loss=np.convolve(t[:,17],np.ones(span),'valid')[use]
        yield i,fresh[use],loss


def prior(p,src,key):
    rows=[]
    for i,new,loss in history_rows(p,src,key):
        def difference(cost):
            prior=CFG['prior_count']
            def avg(a):
                return (cost[a].sum()+prior*cost.mean())/(a.sum()+prior)
            return avg(~new)-avg(new) if len(cost) else 0.
        rows.append([new.sum(),(~new).sum(),difference(loss),difference(rng(p.seed,i,1).permutation(loss))])
    return np.array(rows)


class Trip(Garden):
    def play(self,mask,draw):
        a=np.full(len(mask),10)
        regular=mask & ((self.progress==20)|self.broken)
        if regular.any():
            a[regular]=super().play(regular,draw)
        r=np.flatnonzero(mask&~regular)
        if len(r):
            at=self.progress[r]
            # Resume an interrupted preview via the preceding waypoint.
            previous=self.path[r,(at-1).clip(0)]
            previous=np.where(at==0,self.start[r],previous)
            aligned=self.y.pos[r]==previous
            assert (aligned|(at<=8)).all()
            begin=r[aligned&(at==8)]
            self.began[begin]=self.elapsed
            target=np.where(aligned,self.path[r,at],previous)
            dst=G.D[self.y.pos[r]]
            d=abs(G.X[dst]-G.X[target,None])+abs(G.Y[dst]-G.Y[target,None])
            action=d.argmin(1)
            self.y.pos[r]=dst[np.arange(len(r)),action]
            assert (self.y.pos[r[aligned]]==target[aligned]).all()
            a[r]=action
            self.progress[r[aligned]]+=1
            self.arrived[r[aligned&(at==11)]]=self.elapsed
            self.home[r[aligned&(at==19)]]=self.elapsed
        return a[mask]

    def step(self):
        t=self.elapsed
        z=super().step()
        self.broken|=(z[:,5]>10)&(self.progress>8)&(self.progress<20)
        due=(self.arrived>=0)&(t==self.arrived+8)&self.storm&(self.route!=0)
        sheltered=(self.y.pos[:,None]==self.sites[:,:2]).any(1)
        hit=due&~sheltered
        self.hit[hit]=t
        self.y.energy[hit]-=CFG['loss']
        self.spent[hit]+=CFG['loss']
        z[:,6]=self.y.energy
        self.elapsed+=1
        return z


def execute(p):
    # Flatten identity x two previews x seven routes for a single shared clock.
    ids=p.ids.copy()
    n=len(ids)
    for obj in [p,p.y]:
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                setattr(obj,k,np.repeat(v,14,axis=0))
    p.y.r=np.arange(n*14)
    p.expand(CFG['width'])
    p.route=np.tile(np.arange(7),2*n)
    side=np.tile(np.repeat([0,1],7),n)
    sign=(G.X[p.sites[:,0]]>0).astype(int)
    p.path=PATHS[sign,side,p.route]
    p.start=p.path[:,7]
    assert (p.start[:,None]==p.tree).any(1).all()
    for j in (0,1):
        r=(p.route>0)&((p.route-1)%3==j)
        np.testing.assert_array_equal(p.path[r,-1],p.sites[r,j])
    p.y.pos[:]=p.start
    p.progress=np.zeros(n*14,int)
    p.elapsed=0
    p.broken=np.zeros(n*14,bool)
    p.storm=np.repeat([rng(p.seed,i,2).random()<CFG['wind_probability'] for i in ids],14)
    for k in ['began','arrived','home','hit']:
        setattr(p,k,np.full(n*14,-1))
    z=p.run(K)
    assert p.alive.all() and (z[:,:,6]>0).all()
    def shape(v):
        return v.reshape(n,2,7,*v.shape[1:])
    rec={k:shape(getattr(p,k)) for k in ['began','arrived','home','hit','broken','progress']}
    # No future action, destination or mirrored preview may change the start time.
    assert (rec['began']==rec['began'][:,0,0,None,None]).all()
    assert ((p.arrived<0)|(p.arrived+8<K)).all()
    assert ((p.began<0)|(p.began+11<K)).all()
    assert ((p.home<0)|(p.home==p.began+11)).all()
    rec.update(storm=p.storm[::14],start=p.start[::14],trace=shape(z))
    return rec


def run(case):
    seed,arm,history=case
    src=source(seed,history)
    key=f'{arm}-{seed}.npz'
    p=Trip.load(src/f'end-{key}')
    natural=history=='incidental'
    assert p.tick==DAY*(58 if natural else 57) and p.width==21
    output=dict(ids=p.ids,weights=p.weights,sites=p.sites,
                examples=p.encounters if natural else np.full((len(p.ids),2),6),
                past=prior(p,src,key) if natural else np.zeros((len(p.ids),4)),
                noise=np.stack([rng(seed,i,3).gumbel(size=3) for i in p.ids]))
    output.update(execute(p))
    RAW.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(RAW/f'{history}-{key}',**output)
    print(seed,arm,history,'offered',int((output['began'][:,0,0]>=0).sum()),flush=True)


if __name__=='__main__':
    cases=[(s,a,h) for s in (list(map(int,sys.argv[1:])) or SEEDS)
           for a in CFG['arms'] for h in ('incidental','training')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,cases))
