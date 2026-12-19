"""Post-hoc, separate previous meals and match the location and direction."""
from concurrent.futures import ProcessPoolExecutor
from flower import (OUT,RAW,NAT,CFG,SEEDS,GROUPS,TIMES,W,np,source,propose,write_csv)
from walk import execute,feedback
from summary import measures,MEASURES

DIR=OUT/'attribution'
LABELS=['after','matched','both']
# Use the three identical information-seeking channels in propose, keeping the
# existing score, noise, navigation and feedback machinery untouched.
CHANNELS=[0,3,4]


def estimates(seed,key,ids):
    with np.load(source(seed)/f'wide-{key}') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        z,start=f['trace'],f['start']
    rows=[]
    assert CFG['horizon']==4
    for origin,x in zip(start,z):
        a=x[:,5].astype(int)
        t=np.flatnonzero(a[:-3]<4)
        token=4*np.r_[origin,x[:-1,0].astype(int)][t]+a[t]
        _,first,ix,count=np.unique(token,return_index=True,return_inverse=True,return_counts=True)
        ix=ix.ravel()
        use=np.isin(np.arange(len(t)),first)
        e=x[:,6].astype(float)
        prev=np.r_[e[0]+.5-x[0,12],e[:-1]]
        gain=np.maximum(0,np.maximum(64-prev,0)-np.maximum(64-e,0))/28
        # Every later digestive gain must correspond to a meal two steps earlier.
        assert (gain[t+2]==0).all()
        assert np.isin(a[t[gain[t+3]>0]+1],[11,12]).all()
        late=gain[t+2]+gain[t+3]
        all_gain=gain[t]+gain[t+1]+late
        k=CFG['prior']
        def gap(r):
            def avg(mask):
                return (r[mask].sum()+k*r.mean())/(mask.sum()+k)
            return avg(use)-avg(~use)
        def matched(r):
            ok=count>1
            repeat=np.bincount(ix,weights=r)-r[first]
            return (r[first[ok]]-repeat[ok]/(count[ok]-1)).sum()/(ok.sum()+k)
        rows.append([gap(all_gain),gap(late),matched(all_gain),matched(late),
                     all_gain.sum(),late.sum(),(count>1).sum()])
    return np.array(rows)


def run(case):
    seed,arm=case
    key=f'{arm}-{seed}.npz'
    with np.load(RAW/key) as f:
        d={k:f[k] for k in ('ids','site','wake','eligible','env','info','t0','past')}
    with np.load(NAT/f'life-{key}') as f:
        d['trace']=f['trace']
    a=estimates(seed,key,d['ids'])
    np.testing.assert_allclose(a[:,0],d['past'][:,2],atol=1e-12)
    proposals=propose(seed,d,d['past'],d['env'],d['info'],alternative=a[:,1:4])
    for k in ('take','command'):
        proposals[k][:,:,5:]=-1
    d.update(proposals)
    d['estimates']=a
    paths=execute(seed,key,d,d['take'])
    d.pop('trace')
    d.update(paths)
    d.update(feedback(d))
    DIR.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DIR/key,**d)
    print(seed,arm,len(d['keys']),flush=True)


def report(g,seeds):
    all_keys=[]
    all_est=[]
    all_test=[]
    for s in seeds:
        for arm in CFG['arms']:
            key=f'{arm}-{s}.npz'
            with np.load(DIR/key) as f,np.load(RAW/key) as orig:
                np.testing.assert_array_equal(f['take'][:,:,1],orig['take'][:,:,1])
                np.testing.assert_array_equal(f['command'][:,:,1],orig['command'][:,:,1])
                ok=f['eligible'].astype(bool)
                m=measures(f)[...,MEASURES.index('test')]
                all_test.append(m[ok].astype(float))
                all_keys.extend([(s,int(i)) for i in f['ids'][ok]])
                all_est.append(f['estimates'][ok])
    a=np.vstack(all_est)
    test=np.concatenate(all_test)
    ids,ix=np.unique(all_keys,axis=0,return_inverse=True)
    ix=ix.ravel()
    n=len(ids)
    boot=np.random.default_rng(CFG['rng']).multinomial(n,np.full(n,1/n),size=CFG['bootstrap']).astype(float)
    denom=boot@np.bincount(ix)
    for h,timing in enumerate(TIMES):
        for j,ch in enumerate(CHANNELS):
            diff=test[:,h,ch]-test[:,h,1]
            lo,hi=np.percentile(boot@np.bincount(ix,weights=diff)/denom,[2.5,97.5])
            yield dict(group=g,timing=timing,method=LABELS[j],paths=len(a),births=n,
                       mean=a[:,j+1].mean(),positive=int((a[:,j+1]>0).sum()),matched_pairs=a[:,6].mean(),
                       old_meal_fraction=1-a[:,5].sum()/a[:,4].sum(),events=int(test[:,h,ch].sum()),
                       rate=test[:,h,ch].mean(),reference=test[:,h,1].mean(),delta=diff.mean(),low=lo,high=hi)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[(s,a) for s in SEEDS for a in CFG['arms']]))
    write_csv(DIR/'summary.csv',[r for g,seeds in GROUPS.items() for r in report(g,seeds)])
