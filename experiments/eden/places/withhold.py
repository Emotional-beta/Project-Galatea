"""Paired follow-up: keep the exact same field and body, withhold place weights."""
from learn import ROOT, Garden, RNG, CFG, np, cases, write_csv
from place_report import read, GROUPS
from visits import stats, walk
from incidental import OUT


def check(seed,arm):
    key=f'{arm}-{seed}.npz'
    p=Garden.load(OUT/f'end-{key}')
    # B was observed only outside the sites, its weight is unchanged by removing A at X.
    np.testing.assert_array_equal(p.weights[:,0,1],p.weights[:,1,1])
    np.testing.assert_array_equal(p.weights[:,0,3],0)
    np.testing.assert_array_equal(p.weights[:,1,2],0)
    p.weights[:,:,2:]=0
    draw=np.stack([np.random.default_rng([RNG,int(i),seed,703]).gumbel(size=(CFG['free_days']*144//12,3))
                   for i in p.ids])
    ref=walk(p,0,True,False,draw)
    records=[]
    with np.load(OUT/f'life-{key}') as z:
        for j in (0,1):
            full=z[f'warning{j}']
            no=p.encounters[:,j]==0
            np.testing.assert_array_equal(full[no],ref[no])
            actual=stats(p,full,j)['hit']
            base=stats(p,ref,j)['hit']
            for i,ident in enumerate(p.ids):
                records.append(dict(seed=seed,id=ident,arm=arm,site=j,
                                    visits=p.visits[i,j],events=p.encounters[i,j],
                                    actual=int(actual[i]),base=int(base[i])))
    np.savez_compressed(OUT/f'withheld-{key}',ids=p.ids,trace=ref)
    return records


def summarize():
    summaries=[]
    for label,seeds in GROUPS.items():
        rows=[r for s,a in cases(seeds) for r in check(s,a)]
        write_csv(OUT/f'paired-{label}.csv',rows)
        ids=sorted({(r['seed'],r['id']) for r in rows})
        mp={k:i for i,k in enumerate(ids)}
        ix=np.random.default_rng(27004).integers(len(ids),size=(5000,len(ids)))
        for name,lower,upper in [('all',0,1000),('none',0,0),('once',1,1),('repeated',2,1000),('exposed',1,1000)]:
            data=np.zeros((len(ids),3))
            for r in rows:
                if lower<=r['events']<=upper:
                    data[mp[r['seed'],r['id']]]+=[1,r['actual'],r['base']]
            if data.sum()==0:continue
            s,x,y=data.T
            n=s[ix].sum(1)
            valid=n>0
            diffs=(x-y)[ix].sum(1)[valid]/n[valid]
            lo,hi=np.percentile(diffs,[2.5,97.5])
            summaries.append(dict(group=label,events=name,views=int(s.sum()),births=int((s>0).sum()),
                                  reached=int(x.sum()),without=int(y.sum()),effect=(x-y).sum()/s.sum(),lower=lo,upper=hi))
    write_csv(OUT/'paired.csv',summaries)


if __name__=='__main__':
    summarize()
