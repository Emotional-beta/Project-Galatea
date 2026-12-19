"""Pre-specified exposed choices and out-of-period predictions for 002-F."""
from concurrent.futures import ProcessPoolExecutor
from meadow import (GROUPS,SEEDS,CFG,DAY,LENGTH,G,RAW,OUT,np,key,rng,write_csv)

NAMES=('bed','wheel','bells','stones')
WEEK=DAY*7


def panel(note):
    patch,a,b,hand,signal=note.transpose(2,0,1)
    two=(b>=0)&(hand>=0)
    result={}
    for k in range(4):
        offered=(a==k)|(b==k)
        chosen=hand==k
        assert (offered|~chosen).all()
        result[NAMES[k]]=chosen.sum(1)
        result['offer_'+NAMES[k]]=offered.sum(1)
        result['change_'+NAMES[k]]=(chosen&(signal==1)).sum(1)
        result['pair_'+NAMES[k]]=(two&offered).sum(1)
        result['win_'+NAMES[k]]=(two&chosen).sum(1)
    result['hands']=(hand>=0).sum(1)
    result['pairs']=two.sum(1)
    result['far_touch']=((hand>=0)&(patch>=2)).sum(1)
    result['far_near']=(patch>=2).sum(1)
    return result


def favorite(counts,seed,ids,tag):
    # A fixed independent tie-break for each identity and phase.
    return np.array([(row+rng(seed,i,tag).random(4)).argmax() for row,i in zip(counts,ids)])


def matrix(d,prefix=''):
    return np.column_stack([d[prefix+k] for k in NAMES])


def record(pair):
    seed,arm=pair
    token=key(seed,arm)
    people=[]
    weeks=[]
    for part in ['early','keep','swap']:
        with np.load(RAW/f'{part}-{token}') as f:
            ids=f['ids']
            layout=f['layout']
            note=f['note']
            z=f['trace']
        n=len(ids)
        rows=np.arange(n)
        counts=panel(note)
        num=matrix(counts)
        top=favorite(num,seed,ids,11 if part=='early' else 12)
        if part=='early':
            fav=top
            order=layout
            slot=(order==fav[:,None]).argmax(1)
            # Compare another identity in the same seed and childhood.
            permutation=np.argsort(ids)
            other=np.empty_like(fav)
            other[permutation]=fav[np.roll(permutation,1)]
            last=favorite(matrix(panel(note[:,WEEK:])),seed,ids,13)
            tie=(num==num.max(1,keepdims=True)).sum(1)>1
            baseline=matrix(counts,'offer_')
            chance=favorite(baseline,seed,ids,14)
        else:
            np.testing.assert_array_equal(layout,np.roll(order,2 if part=='swap' else 0,axis=1))
        old=layout[rows,slot]
        selected={'own':fav,'other':other,'location':old,'recent':last,'access':chance}
        data=dict(seed=np.full(n,seed),arm=[arm]*n,id=ids,phase=[part]*n,
                  first=fav,top=top,tie=tie,unique=(num==num.max(1,keepdims=True)).sum(1)==1,
                  old_slot=slot,layout=[''.join(map(str,row)) for row in layout],**counts)
        for label,goal in selected.items():
            data[label+'_kind']=goal
            data[label+'_hit']=(goal==top).astype(int)
            data[label+'_n']=matrix(counts,'pair_')[rows,goal]
            data[label+'_k']=matrix(counts,'win_')[rows,goal]
            data[label+'_total']=num[rows,goal]
        if part=='early':
            early_pairs=matrix(counts,'pair_')
            early_pick=matrix(counts,'win_')
        later=panel(note[:,DAY:])
        data['day2_n']=matrix(later,'pair_')[rows,fav]
        data['day2_k']=matrix(later,'win_')[rows,fav]
        # Exploratory specificity: retain the half-sample ranking of all four
        # activities, correcting for the actual two-way choices on offer.
        gap=2*matrix(counts,'win_')-matrix(counts,'pair_')
        firstgap=2*early_pick-early_pairs
        data['match_all']=(gap*firstgap).sum(1)
        data['distinct']=(num>0).sum(1)
        for i in rows:
            people.append({k:v[i] for k,v in data.items()})
        for week in range(2):
            cut=slice(week*WEEK,(week+1)*WEEK)
            sub=z[:,cut]
            p=sub[:,:,0].astype(int)
            a=sub[:,:,5]
            radius=np.maximum(abs(G.X[p]),abs(G.Y[p]))
            assert (sub[:,:,15]==1).all()
            record=panel(note[:,cut])
            for i in rows:
                cells,visits=np.unique(p[i],return_counts=True)
                probs=visits/WEEK
                weeks.append(dict(seed=seed,arm=arm,id=ids[i],phase=part,
                    week=week+1+2*(part!='early'),cells=len(cells),radius=radius[i].max(),
                    beyond45=int(radius[i].max()>22),beyond53=int(radius[i].max()>26),
                    entropy=-(probs*np.log2(probs)).sum(),meals=np.isin(a[i],[11,12]).sum(),
                    sleep=(a[i]==13).sum()*10,food=np.isin(a[i],[11,12,14,15]).sum()*10,
                    floor=sub[i,:,6].min(),alive=int(sub[i,-1,15]),**{k:v[i] for k,v in record.items()}))
    return people,weeks


def summarize(group,people):
    ids=np.unique([(r['seed'],r['id']) for r in people],axis=0)
    n=len(ids)
    sample=np.random.default_rng(CFG['seed']).multinomial(n,np.full(n,1/n),size=CFG['resamples']).astype(float)
    assert len(people)==9*n
    for part in ('keep','swap'):
        d=[r for r in people if r['phase']==part]
        cluster=np.unique([(r['seed'],r['id']) for r in d],axis=0,return_inverse=True)[1].ravel()
        assert (np.bincount(cluster)==3).all()
        def ratio(label,metric):
            if metric=='pairs':
                a,b=label+'_k',label+'_n'
            elif metric=='top':
                a,b=label+'_hit',None
            elif metric=='share':
                a,b=label+'_total','hands'
            x=np.array([r[a] for r in d])
            y=np.array([r[b] for r in d]) if b else np.ones(len(d),int)
            if not y.sum():
                return None
            assert (x<=y).all()
            totals=sample@np.stack([np.bincount(cluster,weights=v) for v in (x,y)],axis=1)
            dist=np.divide(totals[:,0],totals[:,1],out=np.full(len(totals),np.nan),where=totals[:,1]>0)
            return x.sum()/y.sum(),dist,x.sum(),y.sum(),int((y==0).sum())
        for metric in ('pairs','top','share'):
            ref=ratio('other',metric)
            labels=['own','location','access','recent']
            if group!='12301':
                labels.append('other')
            if metric=='pairs':
                labels.append('day2')
            for label in labels:
                result=ratio(label,metric)
                if result is None:
                    continue
                value,distribution,k,m,absent=result
                low,high=np.nanpercentile(distribution,[2.5,97.5])
                compare=group!='12301' and label!='day2'
                lo,hi=np.nanpercentile(distribution-ref[1],[2.5,97.5]) if compare else ('','')
                yield dict(group=group,phase=part,metric=metric,forecast=label,births=n,paths=len(d),
                           no_event=absent,k=k,n=m,rate=value,low=low if n>1 else '',high=high if n>1 else '',
                           vs_other=value-ref[0] if compare else '',diff_low=lo,diff_high=hi)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(record,[(s,a) for s in SEEDS for a in CFG['arms']]))
    people=[r for x,_ in results for r in x]
    weeks=[r for _,x in results for r in x]
    write_csv(OUT/'individual.csv',people)
    write_csv(OUT/'weeks.csv',weeks)
    write_csv(OUT/'choices.csv',[row for name,seeds in GROUPS.items()
            for row in summarize(name,[r for r in people if r['seed'] in seeds])])
