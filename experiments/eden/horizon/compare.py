"""Paired decisions, actual outcomes and cluster bootstrap, one vote per recorded view."""
from trail import (CFG, GROUPS, OUT, RAW, predictions, np, write_csv, source,
                   Garden, prior, history_rows, rng)

DEST=OUT/'choices'
GATES=['open','closed','irrelevant','surprise','erase']
MODELS=['learned','flat','shuffle','reverse','bonus','guided','joint','randomized','swapped']
RATES=['out','new','repeat','direction','new_end','repeat_end','returned','cold','two_way','expected_out','expected_direction']
RATES+=['toward_new','toward_repeat','expected_two_way']


def risk_pairs(seed,arm,d):
    src=source(seed,'incidental')
    key=f'{arm}-{seed}.npz'
    p=Garden.load(src/f'end-{key}')
    np.testing.assert_array_equal(prior(p,src,key),d['past'])
    pairs=[]
    for ident,new,cost in history_rows(p,src,key):
        hit=cost>0
        def rate(mask,observed):
            count=CFG['prior_count']
            return (observed[mask].sum()+count*observed.mean())/(mask.sum()+count)
        assert len(hit)
        pairs.append([[rate(new,x),rate(~new,x)] for x in [hit,rng(seed,ident,1).permutation(hit)]])
    return np.array(pairs)


def read(seed,arm,history):
    with np.load(RAW/f'{history}-{arm}-{seed}.npz') as f:
        d={k:f[k] for k in f.files if k!='trace'}
    n=len(d['ids'])
    i,j,f=np.indices((n,2,2)).reshape(3,-1)
    w=d['weights'][i,j]
    outside=w[:,1].clip(0,CFG['loss'])
    local=predictions(w)[np.arange(len(i)),j]
    examples=d['examples'][i,j]
    if history=='incidental':
        np.testing.assert_array_equal(local[examples==0],outside[examples==0])
    assert (local<=outside).all()
    offered=d['began'][i,f,0]>=0
    noise=d['noise'][i]*CFG['temperature']
    past=d['past'][i]
    diff=past[:,2]
    features={'learned':diff,'flat':0*diff,'shuffle':past[:,3],
              'reverse':-diff,'bonus':diff*0+CFG['new_bonus']} if history=='incidental' else {'guided':diff}
    index=np.column_stack([np.full(len(i),seed),d['ids'][i],np.full(len(i),CFG['arms'].index(arm)),j,f,examples])
    rows={}
    saved=dict(index=index,local=local,outside=outside,past=past,offered=offered)
    interaction={}
    if history=='incidental':
        risk=risk_pairs(seed,arm,d)[i]
        saved['rates']=risk
        interaction=dict(joint=risk[:,0],randomized=risk[:,1],swapped=risk[:,0,::-1])
        features.update({k:0*diff for k in interaction})
    # Two physical axes, with a common draw for the same direction even when familiarity changes.
    for model,gap in features.items():
        effect=np.where(f==0,-1,1)*gap/2
        values=np.column_stack((effect,-effect,np.zeros(len(i))))
        for gate in GATES:
            informed=gate in ('open','irrelevant','surprise')
            access=gate in ('open','irrelevant','erase')
            risk=local if informed else outside
            score=values.copy()
            if model in interaction:
                q=interaction[model]
                score[:,:2]-=risk[:,None]*np.where(f[:,None]==0,q[:,::-1],q)
            else:
                score[:,:2]-=risk[:,None]*CFG['wind_probability']
            choice=(score+noise).argmax(1)
            choice[~offered]=2
            binary=(score+noise)[:,:2].argmax(1)
            route=np.where(choice==2,0,1+3*choice+(j if access else 2))
            key=i,f,route
            arrived=d['arrived'][key]>=0
            back=d['home'][key]>=0
            cold=d['hit'][key]>=0
            out=choice!=2
            new=choice==1-f
            old=choice==f
            assert not (cold&~(out&arrived&d['storm'][i])).any()
            assert not (cold&back&access).any()
            if not access:
                np.testing.assert_array_equal(cold,out&arrived&d['storm'][i])
            weights=np.exp(score/CFG['temperature'])
            prob=weights/weights.sum(1,keepdims=True)*offered[:,None]
            r=np.arange(len(i))
            toward=(binary==1-f)&offered
            m=np.column_stack([out,new,old,new.astype(int)-old,new&arrived,old&arrived,out&back,cold,
                               toward,prob[:,:2].sum(1),prob[r,1-f]-prob[r,f],
                               np.zeros(len(i)),np.zeros(len(i)),
                               weights[r,1-f]/weights[:,:2].sum(1)*offered])
            rows[model,gate]=m
            saved[model+'_'+gate]=route.astype('i1')
            saved[model+'_'+gate+'_binary']=binary.astype('i1')
        # Switches relative to the observed closure, with the inner path excluded.
        for gate in GATES:
            m=rows[model,gate]
            change=m[:,8]-rows[model,'closed'][:,8]
            m[:,11]=change>0
            m[:,12]=change<0
        # Unseen blockage changes the actual return, never the preceding choice.
        for a,b in [('open','irrelevant'),('open','surprise'),('closed','erase')]:
            np.testing.assert_array_equal(rows[model,a][:,:6],rows[model,b][:,:6])
        np.testing.assert_array_equal(rows[model,'open'],rows[model,'irrelevant'])
        if model not in interaction:
            np.testing.assert_array_equal(rows[model,'closed'][:,8],rows[model,'open'][:,8])
        else:
            # A switch toward an option requires that its perceived exposure was higher.
            a,b=interaction[model].T
            change=rows[model,'open'][:,8]-rows[model,'closed'][:,8]
            assert (change*(a-b)>=0).all()
        # With no experience choices match. The shelter still blocks actual wind.
        np.testing.assert_array_equal(rows[model,'closed'][examples==0,:6],rows[model,'open'][examples==0,:6])
        assert (rows[model,'open'][:,0]>=rows[model,'closed'][:,0]).all()
    if history=='incidental':
        for g in GATES:
            flat=rows['flat',g][:,3].reshape(-1,2)
            np.testing.assert_array_equal(flat.sum(1),0)
            np.testing.assert_array_equal(rows['learned',g][:,3].reshape(-1,2).sum(1),
                                          -rows['reverse',g][:,3].reshape(-1,2).sum(1))
    np.savez_compressed(DEST/f'{history}-{arm}-{seed}.npz',**saved)
    return index,rows


def summarize(group,seeds,history):
    results=[read(s,a,history) for s in seeds for a in CFG['arms']]
    index=np.vstack([x for x,_ in results])
    ids,cluster=np.unique(index[:,:2],axis=0,return_inverse=True)
    cluster=cluster.ravel()
    n=len(ids)
    assert len(index)==12*n
    rng=np.random.default_rng(CFG['seed'])
    samples=rng.multinomial(n,np.full(n,1/n),size=CFG['resamples']).astype(float)
    masks={'all':index[:,5]>=0}
    if history=='incidental':
        masks.update(exposed=index[:,5]>0,none=index[:,5]==0,once=index[:,5]==1,multiple=index[:,5]>1)
    arrays={key:np.vstack([r[key] for _,r in results]) for key in results[0][1]}
    for sub,mask in masks.items():
        if not mask.any():
            continue
        counts=np.bincount(cluster[mask],minlength=n)
        denom=samples@counts
        keep=denom>0
        for model in MODELS:
            if (model,'open') not in arrays or (sub!='all' and model not in ('learned','flat','joint')):
                continue
            x={g:arrays[model,g][mask] for g in GATES}
            difference=x['open']-x['closed']
            totals=np.zeros((n,len(RATES)))
            np.add.at(totals,cluster[mask],difference)
            lo,hi=np.percentile((samples@totals)[keep]/denom[keep,None],[2.5,97.5],axis=0)
            for k,measure in enumerate(RATES):
                yield dict(group=group,model=model,subset=sub,identities=int((counts>0).sum()),
                          views=int(mask.sum()),measure=measure,**{g:x[g][:,k].mean() for g in GATES},
                          delta=difference[:,k].mean(),low=lo[k],high=hi[k])


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[row for g,seeds in GROUPS.items() for h in ('incidental','training') for row in summarize(g,seeds,h)]
    write_csv(DEST/'summary.csv',rows)
    for r in rows:
        if r['group'] in ('old','26303') and r['measure'] in ('out','direction','new','new_end','cold','two_way') and (
                r['subset']=='all' and r['model'] in ('learned','guided','bonus') or
                r['model']=='learned' and r['subset']=='exposed'):
            print(r['group'],r['model'],r['subset'],r['measure'],r['views'],
                  *[round(100*r[k],3) for k in ('open','closed','delta','low','high','surprise')])
