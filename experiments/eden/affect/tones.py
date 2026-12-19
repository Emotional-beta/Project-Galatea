"""C: acquired outcome values in a continuing P world. No new food rewards."""
import os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'days'))
from daylife import Days,DAY,ARMS
ROOT=HERE.parent/'wishes'/'natural'/'results'
OUT=HERE/'results'
ALPHA=.2
GAMMA=.9
SEEDS=(12908,15311,12307)

def learn(g,order='early'):
    bell=np.zeros((len(g),2))
    sound=np.zeros_like(bell)
    window=[]
    for phase in (('links','body') if order=='late' else ('body','links')):
        if phase=='body':
            for r in g.T:
                bell+=ALPHA*(np.column_stack((r,np.zeros_like(r)))-bell)
            direct=bell.copy()
        else:
            for k in range(12):
                # Both sounds see each bell equally often in the balanced
                # control. Use the expectation over the two assignments.
                outcome=bell.mean(1,keepdims=True) if order=='mixed' else bell
                sound+=ALPHA*(GAMMA*outcome-sound)
                bell*=1-ALPHA
                window.append(sound.copy())
    return direct,np.stack(window,axis=1)

class Listener(Days):
    def play(self,mask,draw):
        # A ten-minute option chosen instead of ordinary play, always subordinate to eating/sleeping.
        d=(self.tick-44*DAY)//DAY
        u=self.chance[:,(self.tick-44*DAY)% (DAY*7)]
        eligible=mask & (self.y.obj>=0).all(1)&((u[:,0]<.10)|(self.tries==0))
        # Two demonstrated buttons switch sounds after the first day. Read out
        # their experienced mapping, then select among the current actions.
        flipped=self.side^(d>=1)
        score=np.where(flipped[:,None],self.val[:,::-1],self.val)
        w=np.exp(np.column_stack((score,np.full(len(mask),.04)))/.12)
        cum=w.cumsum(1)/w.sum(1,keepdims=True)
        pick=(u[:,1,None]>cum[:,:2]).sum(1)
        tone=pick^flipped.astype(int)
        use=eligible&(pick<2)
        first=eligible&(self.tries==0)
        self.first_u[first]=u[first,1]
        self.initial[first]=np.where(use[first],1-2*tone[first],0)
        self.tries+=eligible
        self.offers[:,d]+=eligible
        rows=np.flatnonzero(use)
        self.clicks[rows,d,tone[rows]]+=1
        self.val[rows,tone[rows]]*=1-ALPHA
        action=np.full(len(mask),10,int)
        rest=mask&~use
        if rest.any():action[rest]=super().play(rest,draw)
        return action[mask]

def run(case):
    seed,arm=case
    key=f'{arm}-{seed}.npz'
    p=Listener.load(ROOT/f'end-{key}')
    with np.load(ROOT/f'log-{key}') as z:
        np.testing.assert_array_equal(p.ids,z['ids'])
        x=z['trace'][:,:DAY*7]
    # Deficit relative to 64 before and after digestion. No assigned tone value.
    g=[]
    for row in x:
        t=np.flatnonzero(row[:,12]>0)
        t=t[t>0][:12]
        assert len(t)==12
        g.append((np.maximum(64-row[t-1,6],0)-np.maximum(64-row[t,6],0))/28)
    direct,history=learn(np.array(g))
    series=history[:,:,0]
    v=series[:,-1]
    reverse=learn(np.array(g),'late')[1][:,-1]
    mixed=learn(np.array(g),'mixed')[1][:,-1]
    n=len(v)
    p.chance=np.stack([np.random.default_rng([167,int(i),seed]).random((7*DAY,2)) for i in p.ids])
    p.side=np.array([(int(i)+seed)%2 for i in p.ids],bool)
    p.val=np.column_stack((v,np.zeros(n)))
    p.tries=np.zeros(n,int)
    p.clicks=np.zeros((n,7,2),int)
    p.offers=np.zeros((n,7),int)
    p.initial=np.zeros(n,int)
    assert p.tick==44*DAY
    # The first free empty-handed opportunity uses identical prior states in
    # all counterfactuals. Save its draw before later behavior diverges.
    p.first_u=np.zeros(n)
    trace=p.run(7*DAY)
    assert (p.tries>0).all()
    def probe(a,cost=0,swap=False):
        sides=p.side^swap
        pair=np.column_stack((a,np.zeros(n))) if a.ndim==1 else a.copy()
        pair[:,0]-=cost
        score=np.column_stack((pair,np.full(n,.04)))
        score[sides,:2]=score[sides,:2][:,::-1]
        w=np.exp(score/.12)
        pick=(p.first_u[:,None]>(w.cumsum(1)/w.sum(1,keepdims=True))[:,:2]).sum(1)
        return np.where(pick<2,1-2*(pick^sides.astype(int)),0)
    np.testing.assert_array_equal(probe(v),p.initial)
    np.savez_compressed(OUT/f'life-{key}',ids=p.ids,clicks=p.clicks,offers=p.offers,values=series,
                         initial=p.initial,relief=g,body=trace[:,:,[5,6,15]],first_u=p.first_u,side=p.side)
    arrays=dict(first=p.initial,reverse=probe(reverse),scrambled=probe(mixed),direct=probe(direct),
                opposite=probe(history[:,-1,::-1]),
                extra=probe(v,.04),switched=probe(v,swap=True),short=probe(series[:,3]),
                last=probe(series[:,-1]*(1-ALPHA)**12),day1=p.clicks[:,0,0]-p.clicks[:,0,1],
                day2=p.clicks[:,1,0]-p.clicks[:,1,1],day7=p.clicks[:,6,0]-p.clicks[:,6,1],
                heard=p.clicks.sum((1,2)),alive=p.alive.astype(int))
    return [dict(seed=seed,arm=arm,id=int(idx),**{k:int(a[r]) for k,a in arrays.items()}) for r,idx in enumerate(p.ids)]

def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def report(rows):
    stats=[]
    for s in SEEDS:
        batch=[r for r in rows if r['seed']==s]
        assert len(set(r['id'] for r in batch))==256
        ix=np.random.default_rng(s).integers(256,size=(5000,256))
        for name in list(rows[0])[3:]:
            a=np.array([r[name] for r in batch])
            ref=np.array([r['reverse'] for r in batch]) if name in ('first','extra','direct','short') else np.zeros_like(a)
            by=np.array([np.mean((a-ref)[[j for j,r in enumerate(batch) if r['id']==i]]) for i in sorted(set(r['id'] for r in batch))])
            lo,hi=np.percentile(by[ix].mean(1),[2.5,97.5])
            stats.append(dict(seed=s,metric=name,n=len(a),positive=(a>0).sum(),negative=(a<0).sum(),
                     zero=(a==0).sum(),mean=a.mean(),delta=by.mean(),low=lo,high=hi))
    write('summary.csv',stats)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows=sum(pool.map(run,[(s,a) for s in SEEDS for a in ARMS]),[])
    write('paths.csv',rows)
    report(rows)
