"""Prospective recognition from free choices, evaluated by birth identity."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
import csv
import argparse
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent/'results'
DAY = 144
ARMS = ('stable','replay','change')
WINDOWS = ((15,21),(22,30))
TARGETS = ('active','handle')
NC = 25*3*3*2*2


def scenes(trace,first,start,end):
    # Exclude the first tick of a block. Layout changes take effect before action.
    lo,hi = (start-1)*DAY,end*DAY
    pre = trace[:,lo:hi-1]
    a = trace[:,lo+1:hi,5].astype(int)
    p,x,y,red = [pre[:,:,i].astype(int) for i in (0,1,2,3)]
    live = pre[:,:,15]>0
    free = live & (a<=10)
    hand = (x<0).astype(int)+2*(y<0)
    def distance(q):
        return abs(q%5-p%5)+abs(q//5-p//5)
    near = np.minimum(distance(x),distance(y))
    reach = np.where(hand>0,1,np.where(near==0,2,(near==1).astype(int)))
    horizontal = p%5
    moves = 4-(horizontal==0)-(horizontal==4)-(p<5)-(p>=20)
    handles = (reach>0).astype(int)+moves*(reach==2)
    handle = (a>=4)&(a<=9)
    push = (a>=5)&(a<=8)
    assert not np.any(free & handle & (reach==0))
    assert not np.any(free & push & (reach!=2))
    assert not np.any(free & (a==4) & (hand==0))
    assert not np.any(free & (a==9) & (hand!=0))
    direction = np.where(push,a-5,a)
    illegal = ((direction==0)&(horizontal==0) | (direction==1)&(horizontal==4) |
               (direction==2)&(p<5) | (direction==3)&(p>=20))
    assert not np.any(free & ((a<4)|push) & illegal)
    scene = (((p*3+hand)*3+reach)*2+(red==14))*2+first[:,None]
    for target in TARGETS:
        if target=='active':
            mask,truth,base = free,a!=10,np.full(a.shape,.5)
        else:
            mask,truth,base = free&(reach>0),handle,.5*handles/(moves+handles)
        i,t = np.nonzero(mask)
        yield target,(i,scene[i,t],hand[i,t],p[i,t]%2,truth[i,t].astype(float),base[i,t])


def sums(i,key,n,width,w=None):
    return np.bincount(i*width+key,weights=w,minlength=n*width).reshape(n,width)


def prior(history,n,cross):
    i,s,h,par,y,b = history
    count = sums(i,s,n,NC)
    positive = sums(i,s,n,NC,y)
    # Exclude each recipient from the reference population.
    ref = (positive.sum(0)-positive,count.sum(0)-count)
    k = h*2+par if cross else h
    width = 6 if cross else 3
    cnt = sums(i,k,n,width)
    adj = np.clip(sums(i,k,n,width,y-b)/(cnt+64),-.2,.2)
    freq = (sums(i,k,n,width,y)+1)/(cnt+2)
    # Histories arrive in chronological order for each subject.
    recent = np.full((n,width),.5)
    for col in range(width):
        keep = k==col
        who = i[keep]
        last = np.cumsum(cnt[:,col])[who]-np.arange(len(who))<=4
        val = np.bincount(who[last],weights=y[keep][last],minlength=n)
        recent[:,col] = (val+1)/(np.minimum(cnt[:,col],4)+2)
    return ref,adj,freq,recent


def score(reference,future):
    (success,total),adjust,freq,recent = reference
    i,s,h,par,y,b = future
    n,width = adjust.shape
    k = h*2+(1-par) if width==6 else h
    pred = (success[i,s]+32*b)/(total[i,s]+32)
    # Matrices compare all possible history donors without recomputing scenes.
    count = sums(i,k,n,width)
    den = count.sum(1)
    divisor = np.maximum(1,den)
    group = np.bincount(i,weights=(y-pred)**2,minlength=n)/divisor
    assert np.all((pred>=0)&(pred<=1))
    # Keep forecasts in [0,1] with the same scaling for every donor.
    scale = np.minimum(1.,np.minimum(pred,1-pred)/.2)
    cross = sums(i,k,n,width,(y-pred)*scale)
    weight = sums(i,k,n,width,scale**2)
    gain = (2*cross@adjust.T-weight@(adjust**2).T)/divisor[:,None]
    def loss(x):
        return np.bincount(i,weights=(y-x[i,k])**2,minlength=n)/divisor
    return den,group,loss(freq),loss(recent),gain


def summarize(rows,blocks,seed):
    rng = np.random.default_rng(seed)
    den,group,freq,recent,gain = [np.stack(x) for x in zip(*rows)]
    valid = den>0
    useful = valid.any(0)
    n = len(blocks)
    def avg(x):
        return x.sum(axis=0)/np.maximum(valid.sum(0),1)
    matrix = gain.sum(axis=0)/np.maximum(valid.sum(0),1)[:,None]
    observed = matrix.diagonal()[useful]
    if not len(observed):
        raise ValueError('No free choices')
    lo,hi = np.quantile(rng.choice(observed,(2000,len(observed))).mean(1),[.025,.975])
    donors = np.empty((2000,n),int)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks==b)
        donors[:,idx] = rng.permuted(np.broadcast_to(idx,(2000,len(idx))),axis=1)
    null = matrix[np.arange(n),donors][:,useful].mean(1)
    base = avg(group)[useful].mean()
    return dict(n=int(useful.sum()),branches=int(valid.sum()),choices=int(den.sum()),
                group=base,personal=base-observed.mean(),freq=avg(freq)[useful].mean(),
                recent=avg(recent)[useful].mean(),gain=observed.mean(),low=lo,high=hi,
                permuted_gain=null.mean(),p=(1+(null>=observed.mean()).sum())/2001)


def analyze(seed,mode='gru'):
    rows = {}
    counts = []
    for arm in ARMS:
        with np.load(OUT/f'log-{mode}-{arm}-{seed}.npz') as z:
            idx = np.argsort(z['ids'])
            ids = z['ids'][idx]
            trace = z['trace'][idx]
        n = len(ids)
        assert len(np.unique(ids))==n and trace.shape==(n,30*DAY,16)
        first = np.array([np.random.default_rng([5561,seed,int(i)]).integers(2) for i in ids])
        block = 2*first+(trace[:,0,3]==14)
        if arm==ARMS[0]:
            shared,blocks = ids,block
        np.testing.assert_array_equal(shared,ids)
        np.testing.assert_array_equal(blocks,block)
        counts.append((trace[:,-1,15]==0).sum())
        models = {(target,cross):prior(data,n,cross) for target,data in scenes(trace,first,1,7)
                  for cross in (False,True)}
        for start,end in WINDOWS:
            for target,future in scenes(trace,first,start,end):
                for cross in (False,True):
                    key = (start,end,target,cross)
                    rows.setdefault(key,[]).append(score(models[target,cross],future))
        del trace
    for (start,end,target,cross),data in rows.items():
        complete = np.flatnonzero(np.all([row[0]>0 for row in data],axis=0))
        common = [tuple(x[complete] for x in row[:-1])+(row[-1][np.ix_(complete,complete)],)
                  for row in data]
        check = summarize(common,blocks[complete],seed)
        yield dict(seed=seed,start=start,end=end,target=target,cross=cross,
                   deaths_by_arm='/'.join(map(str,counts)),**summarize(data,blocks,seed),
                   complete_n=check['n'],complete_gain=check['gain'],complete_p=check['p'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seeds',nargs='*',type=int,default=[12908,12307])
    parser.add_argument('--mode',default='gru',help='mode in log-{mode}-{arm}-{seed}.npz')
    args = parser.parse_args()
    prefix = 'recognition' if args.mode=='gru' else f'recognition-{args.mode}'
    for seed in args.seeds:
        rows = list(analyze(seed,args.mode))
        with (OUT/f'{prefix}-{seed}.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print(seed,rows[0])
