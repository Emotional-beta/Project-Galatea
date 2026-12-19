"""Paired effects of evidence, retaining missed opportunities and early choices."""
from flower import (RAW,OUT,CFG,GROUPS,TIMES,MODES,W,np,write_csv)

MEASURES=('early','early_test','recall','start','arrive','press','test','both','learn','broken')
BASES={'open':'solved','solved':'solved','noise':'solved','flat':'solved',
       'bonus':'solved','shuffled':'solved','reversed':'solved'}


def measures(d):
    t=d['take']
    w=d['wake'][:,None,None]
    r=d['route']
    def get(k):
        return np.r_[d[k],-1][r]
    reach,touch,stop=map(get,('reach','touch','interrupt'))
    end=w+W
    early=(t>=0)&(t<w)
    single=(d['command']>=0)&(d['command']<2)
    begin=(t>=w)&(t>=0)&(t<end)
    arrived=begin&(reach>=t)&(reach<end)
    press=arrived&(touch>=t)&(touch<end)
    test=press&single
    learned=test&(d['prediction2']!=1)&(d['prediction2']==d['truth_other']*2)
    learned[:,:,1]=False # Solved before departure.
    assert (press<=arrived).all() and (arrived<=begin).all()
    assert (d['output'][press]>=0).all()
    assert not (early[:,1]).any()
    assert not learned[:,:,2].any()
    assert (learned[:,:,0]==test[:,:,0]).all()
    first=d['first'][:,1,None,None]
    recall=np.broadcast_to(first>=0,t.shape)&~early
    assert (recall>=begin).all()
    return np.stack([early,early&single&(touch>=0)&(touch<w),recall,begin,arrived,press,
                     test,press&~single,learned,begin&(stop>=0)&(stop<end)],axis=-1)


def rows(group,seeds):
    all_data=[]
    for s in seeds:
        for a in CFG['arms']:
            with np.load(RAW/f'{a}-{s}.npz') as d:
                v=measures(d)
                k=np.column_stack([np.full(len(v),s),d['ids'],d['eligible'],d['past'][:,2],
                                   d['past'][:,3],d['returned'],d['t0']>=0,d['sleep']])
                all_data.append((k,v))
    fields=np.vstack([k for k,_ in all_data])
    m=np.concatenate([v for _,v in all_data]).astype(float)
    ids,ix=np.unique(fields[:,:2],axis=0,return_inverse=True)
    ix=ix.ravel()
    n=len(ids)
    assert len(m)==3*n
    weights=np.random.default_rng(CFG['rng']).multinomial(n,np.full(n,1/n),size=CFG['bootstrap']).astype(float)
    eligible=fields[:,2]>0
    for sample,ok in [('eligible',eligible),('all',np.ones(len(m),bool)),
                      ('positive',eligible&(fields[:,3]>0)),('nonpositive',eligible&(fields[:,3]<=0))]:
        if not ok.any():
            continue
        count=np.bincount(ix[ok],minlength=n)
        denom=weights@count
        valid=denom>0
        for h,timing in enumerate(TIMES):
            cases=[(a,b) for a,b in BASES.items()]+[('open','shuffled'),('open','reversed')]
            if sample!='eligible':
                cases=[('open','solved'),('bonus','solved')]
            for x,y in cases:
                a=m[ok,h,MODES.index(x)]
                b=m[ok,h,MODES.index(y)]
                totals=np.zeros((n,len(MEASURES)))
                np.add.at(totals,ix[ok],a-b)
                low,high=np.percentile((weights@totals)[valid]/denom[valid,None],[2.5,97.5],axis=0)
                for j,metric in enumerate(MEASURES):
                    yield dict(group=group,sample=sample,timing=timing,mode=x,control=y,measure=metric,
                               births=int((count>0).sum()),paths=int(ok.sum()),events=int(a[:,j].sum()),
                               reference_events=int(b[:,j].sum()),rate=a[:,j].mean(),reference=b[:,j].mean(),
                               delta=(a[:,j]-b[:,j]).mean(),low=low[j],high=high[j],
                               value=fields[ok,3].mean(),positive=int((fields[ok,3]>0).sum()))


if __name__=='__main__':
    data=[r for g,seeds in GROUPS.items() for r in rows(g,seeds)]
    write_csv(OUT/'summary.csv',data)
    for r in data:
        if r['group'] in ('old','26404') and r['measure']=='test' and r['sample']=='eligible' and r['mode'] in ('open','bonus'):
            print(r['group'],r['timing'],r['mode'],r['control'],r['events'],r['reference_events'],r['paths'],
                  *[round(r[k]*100,2) for k in ('rate','reference','delta','low','high')])
