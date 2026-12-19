"""Event-level tallies with paired, identity-clustered uncertainty."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from types import SimpleNamespace
from minds import NAMES,STATS
from world import CFG, OUT, GROUPS, D0, PERIOD, key, np, write_csv

PERIODS=[('start',115,120),('early',121,142),('second',143,170),('third',171,198),('last',199,226)]
CUT=CFG['threshold']


def events(seeds):
    arrays=[]
    n=0
    for s in seeds:
        for arm in CFG['arms']:
            with np.load(STATS/key(s,arm)) as z:
                a={k:z[k] for k in z.files if k not in ('ids','labels')}
                m=len(z['ids'])
                assert list(z['labels'])==NAMES
                assert np.array_equal(a['who'],z['ids'][a['row']])
                a['cluster']=n+a['row']
                a['path']=3*a['cluster']+CFG['arms'].index(arm)
                arrays.append(a)
        n+=m
    return SimpleNamespace(**{k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]},n=n)


def div(x,y):
    return x/y if y else ''


def ratio(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)


def score(v,mask,i,threshold=CUT):
    use=mask&(v.day>D0+6)&(v.y==1)
    pos=use&~v.wind
    neg=use&v.wind
    overlap=neg&v.done
    flurry=neg&~v.done
    claim=v.drop[:,i]>=threshold
    name=v.pick[:,i]==v.target
    hits=pos&claim&name
    spec=neg&~claim
    sensitivity=div(hits.sum(),pos.sum())
    specificity=div(spec.sum(),neg.sum())
    stats=dict(sights=mask.sum(),opened=(mask&(v.y==1)).sum(),n_pos=pos.sum(),correct_pos=hits.sum(),
               n_neg=neg.sum(),correct_neg=spec.sum(),n_both=overlap.sum(),false_both=(overlap&claim).sum(),
               n_wind=flurry.sum(),false_wind=(flurry&claim).sum(),
               overruled=div((overlap&claim).sum(),overlap.sum()),sensitivity=sensitivity,
               specificity=specificity,balanced=(sensitivity+specificity)/2 if pos.any() and neg.any() else '',
               top_match=div((name&pos).sum(),pos.sum()),
               brier=np.mean((v.fore[mask,i]-v.y[mask])**2),accuracy=np.mean((np.round(v.fore[mask,i],12)>=.5)==v.y[mask]),
               missing_pos=3*v.n-len(np.unique(v.path[pos])),missing_neg=3*v.n-len(np.unique(v.path[neg])))
    part=np.stack([np.bincount(v.cluster[w],minlength=v.n) for w in [hits,pos,spec,neg]],axis=1)
    return stats,part


def bounds(sample):
    return np.nanpercentile(sample,[2.5,97.5]) if sample is not None and np.isfinite(sample).any() else ('','')


def main():
    stats=[];diffs=[];details=[];weekly=[];thresholds=[]
    for group,seeds in GROUPS.items():
        v=events(seeds)
        n=v.n
        results={}
        for name,lo,hi in PERIODS:
            mask=(v.day>=lo)&(v.day<=hi)
            for i,label in enumerate(NAMES):
                r,counts=score(v,mask,i)
                r=dict(group=group,period=name,model=label,births=n,paths=n*3,**r)
                results[name,label]=r,counts
            if name!='start':
                for threshold in [.1,.2,.35,.5,.7,.85]:
                    d,_=score(v,mask,0,threshold)
                    thresholds.append(dict(group=group,period=name,threshold=threshold,**d))
        # Same draws for each phase, counterfactual readout and childhood.
        boot={}
        if n>1:
            sample=np.random.default_rng(CFG['seed']).multinomial(n,np.full(n,1/n),CFG['resamples']).astype('f8')
            keys=[k for k in results if k[0]!='start']
            values=sample@np.column_stack([results[k][1] for k in keys])
            for k,columns in zip(keys,np.split(values,len(keys),axis=1)):
                a,b,c,d=columns.T
                boot[k]=(ratio(a,b)+ratio(c,d))/2
        for k,(r,counts) in results.items():
            r['low'],r['high']=bounds(boot.get(k))
            stats.append(r)
        key0=('last','full')
        for other in [('early','full')]+[('last',s) for s in NAMES[1:]]:
            low,high=bounds(boot[key0]-boot[other] if n>1 else None)
            diffs.append(dict(group=group,comparison=other[0]+'_'+other[1],
                         gain=results[key0][0]['balanced']-results[other][0]['balanced'],low=low,high=high))
        final=v.day>=199
        subsets=[('lag',v.delay),('activity',v.kind),('garden',v.site),
                 ('childhood',v.path%3),('prior_flurry_known',v.saw_wind.astype(int))]
        for field,x in subsets:
            for val in np.unique(x[final]):
                mask=final&(x==val)
                d,_=score(v,mask,0)
                # Denominators for subgroups are eligible events, not all paths.
                del d['missing_pos'],d['missing_neg']
                details.append(dict(group=group,split=field,level=int(val),**d))
        for week in range(16):
            d,_=score(v,(v.day-115)//7==week,0)
            weekly.append(dict(group=group,week=week+1,**d))
        print(group,n,[(p,results[p,'full'][0]['balanced']) for p in ['early','second','third','last']])
    for file,rows in [('scores',stats),('paired',diffs),('subgroups',details),('weekly',weekly),('thresholds',thresholds)]:
        write_csv(OUT/(file+'.csv'),rows)


if __name__=='__main__':
    main()
