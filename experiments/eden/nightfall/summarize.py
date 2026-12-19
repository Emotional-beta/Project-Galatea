"""Stratified paired bootstrap; one birth identity, three histories per draw."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import (TABLES, np, GROUPS, w, A, PAIRS, METHODS, CFG, ARMS, OUT)


def pct(value):
    return round(float(100*value),6)


def interval(x):
    if not np.isfinite(x).any():
        return ('','')
    return tuple(pct(i) for i in np.nanpercentile(x,[2.5,97.5]))


def cluster(seeds,ids,arms,table,seed_list):
    blocks = []
    for s in seed_list:
        use = np.where(seeds==s)[0]
        ix = use[np.lexsort((arms[use],ids[use]))].reshape(-1,3)
        assert (arms[ix]==np.arange(3)).all() and (ids[ix]==ids[ix[:,0],None]).all()
        assert np.unique(ids[ix]).size==len(ix)
        blocks.append(table[ix].sum(1))
    return blocks


def bootstrap(blocks):
    # Stratification by seed preserves the sizes of the original cohorts.
    rng = np.random.default_rng(CFG['seed']+73)
    b = CFG['resamples']
    boot = np.zeros((b, *blocks[0].shape[1:]), 'f8')
    for sample in blocks:
        n = len(sample)
        frac = np.full(n,1./n)
        m = rng.multinomial(n,frac,b).astype('f8')
        boot += (m @ sample.reshape(n,-1).astype('f8')).reshape(boot.shape)
    return boot


def summarize():
    with np.load(TABLES/'individual.npz') as data:
        seeds,ids,arms,counts,stats,labels,questions = [data[key] for key in
            ('seeds','ids','arms','count','stats','labels','questions')]
        assert list(data['methods']) == METHODS
    pp,comp,detail,stats_rows,details,intervals = [],[],[],[],[],[]
    for name,sub in GROUPS.items():
        mask = np.isin(seeds,sub)
        total = counts[mask].sum(0)
        clusters = cluster(seeds,ids,arms,counts,sub)
        boot = bootstrap(clusters)
        with np.errstate(invalid='ignore'):
            share = boot[:,:,1:]/boot[:,:,:1]
        for r,question in enumerate(questions):
            n = int(total[r,0])
            active = int((counts[mask,r,0]>0).sum())
            for m,label in enumerate(METHODS):
                low,high = interval(share[:,r,m])
                hit = int(total[r,m+1])
                pp.append(dict(group=name,test=question,model=label,paths=mask.sum(),
                    eligible=active,correct=hit,n=n,percent=pct(hit/n) if n else '',
                    low=low,high=high))
            for a,b in PAIRS:
                low,high = interval(share[:,r,A[a]]-share[:,r,A[b]])
                delta = int(total[r,1+A[a]]-total[r,1+A[b]])
                comp.append(dict(group=name,test=question,a=a,b=b,difference=delta,n=n,
                                 pp=pct(delta/n) if n else '',low=low,high=high))
        for group,cut in [(str(s),seeds==s) for s in sub]+[(arm,mask&(arms==j)) for j,arm in enumerate(ARMS)]:
            for q in ('morning3','new3','new_changed','pair','necessary_hit','flip4'):
                if q not in questions: continue
                result = counts[cut,list(questions).index(q)].sum(0)
                n = int(result[0])
                if n:
                    detail.append(dict(group=name,subset=group,test=q,n=n,
                                       **{a:pct(result[1+A[a]]/n) for a in METHODS}))
        s = stats[mask]
        for v,label in enumerate(labels):
            x = s[:,v]
            stats_rows.append(dict(group=name,field=label,n=len(x),total=x.sum(),mean=x.mean(),
                                    low=x.min(),median=np.median(x),high=x.max()))
        samples = bootstrap(cluster(seeds,ids,arms,stats,sub))
        for stem in ('fact_all','fact_late','fact_morning','fact_hand'):
            where = list(labels).index(stem+'.matched')
            for k in range(1,4):
                x,y = s[:,where+k].sum(),s[:,where].sum()
                lo,hi = interval(samples[:,where+k]/samples[:,where])
                intervals.append(dict(group=name,test=stem,reading=labels[where+k].split('.')[1],
                    correct=x,n=y,percent=pct(x/y),low=lo,high=hi))
        print(name, int(mask.sum()), 'paths',flush=True)
    for key,data in [('rates',pp),('pairs',comp),('cohorts',detail),('memory',stats_rows),
                     ('access',intervals)]:
        w.write_csv(OUT/(key+'.csv'),data)


if __name__=='__main__':
    summarize()
