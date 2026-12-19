"""002-E. Time accounting, first conflicts and paired comparisons by birth."""
from bench import RAW,OUT,NAT,CFG,GROUPS,PROFILES,T,DAY,np,write_csv
from hands import DIR,MODES,METRICS

def accounting(z,hand):
    action=z[:,:,5]
    normal=(hand<0)
    fields={'walk':action<4,'other':(action>=4)&(action<10),'rest':(action==10)&normal,
            'flower':~normal,'food':np.isin(action,[11,12,14,15]),'sleep':action==13}
    assert (np.sum(list(fields.values()),axis=0)==1).all()
    return {**{k:v.sum(1)*10 for k,v in fields.items()},
            'meals':np.isin(action,[11,12]).sum(1),'min_energy':z[:,:,6].min(1)}


def compile_group(g,seeds):
    keys=[]
    values=[]
    schedule=[]
    delay=[]
    for s in seeds:
        for a in CFG['arms']:
            key=f'{a}-{s}.npz'
            with np.load(DIR/key) as z:
                ids=z['ids']
                values.append(z['scores'])
                assert list(z['metrics'])==METRICS
            keys.extend((s,int(i)) for i in ids)
            with np.load(RAW/key) as f,np.load(NAT/f'life-{key}') as natural:
                np.testing.assert_array_equal(f['ids'],ids)
                z=f['trace']
                hand=f['hand']
                body=[accounting(natural['trace'],np.full_like(hand[0],-1))]
                body.extend(accounting(x,h) for x,h in zip(z,hand))
                for j,mode in enumerate(('plain',)+PROFILES):
                    for r,ident in enumerate(ids):
                        schedule.append(dict(group=g,seed=s,id=int(ident),arm=a,mode=mode,
                                             **{k:v[r] for k,v in body[j].items()}))
                conflict=f['conflict']
                extended=(conflict>=0)&(hand[2]>=0)
                first=np.where(extended.any(1),extended.argmax(1),T)
                for r,ident in enumerate(ids):
                    t=first[r]
                    np.testing.assert_array_equal(z[0,r,:t],z[2,r,:t])
                    before=after=code=-1
                    category='none'
                    if t<T:
                        code=int(conflict[r,t])
                        assert code==z[0,r,t,5]
                        category='sleep' if code==13 else 'food'
                        actions=(13,) if code==13 else (11,12)
                        def first_body(j):
                            hits=np.flatnonzero(np.isin(z[j,r,t:,5],actions))
                            return int(hits[0]+t) if len(hits) else -1
                        before,after=first_body(0),first_body(2)
                    delay.append(dict(group=g,seed=s,id=int(ident),arm=a,
                                      conflicts=int((conflict[r]>=0).sum()),extra=int(extended[r].sum()),
                                      first=int(t) if t<T else -1,code=code,category=category,
                                      plain=before,flex=after,minutes=10*(after-before) if min(before,after)>=0 else ''))
    birth,ix=np.unique(keys,axis=0,return_inverse=True)
    ix=ix.ravel()
    n=len(birth)
    assert np.equal(np.bincount(ix),3).all()
    # modes x physical outcome x mirror x endpoints
    scores=np.concatenate(values).reshape(3*n,len(MODES),2,2,len(METRICS))
    weights=np.random.default_rng(CFG['rng']).multinomial(n,np.full(n,1/n),size=CFG['reps'])/n
    report=[]
    for subset,obs in [('both',scores.mean((2,3))),('closed',scores[:,:,0].mean(2)),('opens',scores[:,:,1].mean(2))]:
        for j,mode in enumerate(MODES):
            if subset!='both' and mode!='network':
                continue
            x=obs[:,j]
            diff=x-obs[:,0]
            pack=np.zeros((n,len(METRICS)))
            np.add.at(pack,ix,diff/3)
            lo,hi=np.percentile(weights@pack,[2.5,97.5],axis=0)
            for l,k in enumerate(METRICS):
                report.append(dict(group=g,outcome=subset,mode=mode,metric=k,identities=n,paths=3*n,
                                   mean=x[:,l].mean(),median=np.median(x[:,l]),reference=obs[:,0,l].mean(),
                                   delta=diff[:,l].mean(),low=lo[l],high=hi[l]))
    return report,schedule,delay


def main():
    results=[]; body=[]; delay=[]
    for g,seeds in GROUPS.items():
        a,b,c=compile_group(g,seeds)
        results.extend(a);body.extend(b);delay.extend(c)
    write_csv(OUT/'summary.csv',results)
    write_csv(OUT/'time.csv',body)
    write_csv(OUT/'boundary.csv',delay)
    budgets=[]
    for g in GROUPS:
        for mode in ('plain',)+PROFILES:
            subset=[r for r in body if r['group']==g and r['mode']==mode]
            budgets.append(dict(group=g,mode=mode,paths=len(subset),
                                **{k:np.mean([r[k] for r in subset]) for k in list(body[0])[5:]}))
        for kind in ['food','sleep']:
            sub=[r for r in delay if r['group']==g and r['category']==kind]
            minutes=[r['minutes'] for r in sub if r['minutes']!='']
            print(g,kind,len(sub),len(minutes),np.unique(minutes,return_counts=True))
    write_csv(OUT/'budget.csv',budgets)


if __name__=='__main__':
    main()
