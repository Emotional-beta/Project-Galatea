"""Read-only replay of the same encounters with different access to memory."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from world import (CFG, DAY, D0, OUT, PERIOD, RAW, SEEDS, key, np, sys, recall)

STATS=OUT/'readout'
NAMES=['full','yesterday','date','place','action','no_gust','no_motor','untrained','finger']
FIELDS=['sight','first_touch','visible','gust','wild','forecast','drop','pick','finger']


def series(seed,arm,fields=FIELDS):
    chunks=[]
    for i in range(1,5):
        with np.load(RAW/f'part{i}-{key(seed,arm)}') as f:
            chunks.append({k:f[k] for k in fields})
            if i==1:
                meta={k:f[k] for k in ('ids','release','delay')}
    return SimpleNamespace(**meta,**{k:np.concatenate([q[k] for q in chunks],axis=1) for k in fields})


def masks(p,r,j):
    m=p.recent[r,j]
    yesterday=m.copy()
    yesterday[:,1:]=2
    motor=m.copy()
    motor[:,:,:4]=2
    kinds=m.copy()
    kinds[:,:,:4]=np.roll(m[:,:,:4],1,axis=2)
    gust=m.copy()
    gust[:,:,4]=2
    return (m,yesterday,np.roll(m,1,axis=1),p.recent[r,j^1],kinds,gust,motor)


def finger_index(z):
    # The old four effects per activity, with neither a time stamp nor a date.
    return ((z.astype(int)+1)@np.array([27,9,3,1])).astype(int)


def replay(job):
    s,a=job
    v=series(s,a)
    p=SimpleNamespace()
    n=len(v.ids)
    recall.init(p,n)
    data=[]
    counts=np.zeros((n,4,81,2),int)
    score=np.zeros((n,4))
    for t in range(CFG['days']):
        valid=v.sight[:,t]>=0
        r,j=np.where(valid)
        m=len(r)
        obs=v.visible[:,t]
        records=np.concatenate(((v.first_touch[:,t]>=0).astype('u1'),obs),axis=2)
        if m:
            fore=np.full((m,len(NAMES)),.5)
            drop=np.zeros_like(fore)
            pick=np.full(fore.shape,-1,'i1')
            for k,mem in enumerate(masks(p,r,j)):
                if k==0:
                    fore[:,k],drop[:,k],pick[:,k],all_d=recall.read(p,r,mem,1,detail=True)
                else:
                    fore[:,k],drop[:,k],pick[:,k]=recall.read(p,r,mem,1)
            np.testing.assert_allclose(fore[:,0],v.forecast[r,t,j,1],rtol=0,atol=1e-12)
            np.testing.assert_allclose(drop[:,0],v.drop[r,t,j,1],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(pick[:,0],v.pick[r,t,j,1])
            # Fit a separate predictor from the original reflex histories.
            code=finger_index(v.finger[r,t,j])
            kk=np.arange(4)
            q=counts[r[:,None],kk,code]
            loc=(1+q[:,:,1])/(2+q.sum(2))
            fore[:,-1]=(loc*recall.weights(score[r])).sum(1)
            y=obs[r,j,2]
            np.add.at(score,r,np.log(np.where(y[:,None],loc,1-loc)))
            np.add.at(counts,(r[:,None],kk,code,y[:,None]),1)
            lag=v.delay[r].astype(int)
            kind=v.release[r].astype(int)
            target=(lag-1)*4+kind
            before=t-lag
            ok=before>=0
            wind=ok&v.gust[r,before.clip(0),j]
            done=ok&(v.first_touch[r,before.clip(0),j,kind]>=0)
            np.testing.assert_array_equal(y,done|wind)
            np.testing.assert_array_equal(y,v.wild[r,t,j])
            data.append(dict(row=r,who=v.ids[r],day=np.full(m,t+D0+1),site=j,slot=v.sight[r,t,j],
                    delay=lag,kind=kind,target=target,prior=p.exposures[r],wind=wind,done=done,
                    saw_wind=ok&(v.sight[r,before.clip(0),j]>=0),y=y,
                    true_drop=all_d[np.arange(m),target],fore=fore,drop=drop,pick=pick))
        recall.close_day(p,valid,records,v.first_touch[:,t])
    with np.load(RAW/f'end226-{key(s,a)}') as saved:
        for name in vars(p):
            np.testing.assert_array_equal(getattr(p,name),saved[name])
    dest=STATS/key(s,a)
    np.savez_compressed(dest,ids=v.ids,labels=NAMES,**{k:np.concatenate([d[k] for d in data]) for k in data[0]})
    print(s,a,int(p.exposures.sum()),flush=True)


if __name__=='__main__':
    STATS.mkdir(parents=True,exist_ok=True)
    seeds=list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(replay,[(s,a) for s in seeds for a in CFG['arms']]))
