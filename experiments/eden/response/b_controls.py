"""R1-01/02. Re-score frozen questions and align A visibility strata. No simulation."""
import csv

from score_forecast import (np, OUT, A, CFG, GROUPS, ARMS, read, evaluate, MODELS,
                            TRAINING, HISTORIES, token, bootstrap, csvout)


def zero(live, archive):
    split = int(archive['split'])
    log, state = evaluate(live['view'][:,split-1:], live['act'][:,split-1:], split=0)
    assert not log['learned'].any() and not state['weights'].any() and not state['counts'].size
    r,t = np.nonzero(live['view'][:,split:,2]>=0)
    np.testing.assert_array_equal(live['ids'], archive['ids'])
    np.testing.assert_array_equal(r,archive['row'])
    np.testing.assert_array_equal(live['begin']+split+t,archive['tick'])
    np.testing.assert_array_equal(log['target'][r,t+1],archive['target'])
    np.testing.assert_array_equal(log['censored'][r,t+1],archive['censored'])
    p = log['prob'][r,t+1]
    np.testing.assert_array_equal(p,np.float32(1/7))
    return p


def score(live, archive):
    p = zero(live,archive)
    y, row = archive['target'], archive['row']
    a = np.flatnonzero(live['a'])
    b = live['mate'][a]
    np.testing.assert_array_equal(np.sort(np.r_[a,b]),np.arange(len(live['ids'])))
    pair = np.empty(len(live['ids']),int)
    pair[a] = pair[b] = np.arange(len(a))
    keep = y>=0
    def total(mask, weights=None):
        return np.bincount(pair[row[mask]],weights=weights,minlength=len(a))
    info = dict(asked=total(y!=-1), n=total(keep), interrupted=total((y==-2)&~archive['censored']),
                censored=total(archive['censored']))
    labels = np.eye(7)[y[keep]]
    stats = {}
    for training in TRAINING:
        for history in HISTORIES:
            learned = archive[training+'_'+history+'_prob']
            assert learned.shape==p.shape
            np.testing.assert_allclose(learned.sum(2),1,atol=2e-7)
            values = {}
            for name,prob in [('zero',p),('trained',learned)]:
                loss = ((prob[keep]-labels[:,None,:])**2).sum(2)
                for j,model in enumerate(MODELS):
                    values[name+'_'+model] = total(keep,loss[:,j])
                values[name+'_action_gain'] = total(keep,loss[:,1]-loss[:,2])
            for model in MODELS:
                values['gain_'+model] = values['zero_'+model]-values['trained_'+model]
            stats[training,history] = values
    return a,b,info,stats


def table(name):
    with name.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def key(r):
    return int(r['seed']),r['arm'],int(r['a']),int(r['b'])


def collect():
    prior = {key(r):r for r in table(A/'pairs-all.csv')}
    probes = {key(r):r for r in table(OUT/'probes-all.csv')}
    counts = {key(r):r for r in table(OUT/'forecast-counts-all.csv')}
    original = {(key(r),r['training']):r for r in table(OUT/'forecast-pairs-all.csv') if r['subset']=='all'}
    records = []
    for seed in GROUPS['all']:
        for arm in ARMS:
            name = token(seed,arm)
            live = read('live',name)
            with np.load(OUT/'forecasts'/name) as archive:
                a,b,info,stats = score(live,archive)
            for j,(u,v) in enumerate(zip(a,b)):
                k = seed,arm,int(live['ids'][u]),int(live['ids'][v])
                old = prior.pop(k)
                probe,forecast = probes.pop(k), counts.pop(k)
                any_seen = int(old['seen_a_ticks'])+int(old['seen_b_ticks'])>0
                mutual = int(old['mutual_ticks'])>0
                assert any_seen==int(probe['ever_a']) and mutual==int(forecast['seen_A'])
                assert not mutual or any_seen
                row = dict(seed=seed,arm=arm,a=k[2],b=k[3],any_seen=any_seen,mutual=mutual,
                           different=any_seen!=mutual,starts=int(probe['starts']),strict=int(probe['strict']))
                for field,x in info.items():
                    row[field] = int(x[j])
                    assert row[field]==int(forecast['all' if field=='n' else field])
                row['scores'] = {}
                for (training,history),values in stats.items():
                    ref = original[k,training]
                    for m in MODELS:
                        np.testing.assert_allclose(values['trained_'+m][j],float(ref[history+'_'+m+'_sum']))
                    row['scores'][training,history] = {m:x[j] for m,x in values.items()}
                records.append(row)
    assert not prior and not probes and not counts
    return records


def strata(records):
    groups = {str(s):[s] for s in GROUPS['all']}
    for label,seeds in {**groups,**GROUPS}.items():
        for arm in [*ARMS,'all']:
            batch = [r for r in records if r['seed'] in seeds and arm in ('all',r['arm'])]
            diff = [r for r in batch if r['different']]
            def distinct(rows):
                return len({(r['seed'],r['a'],r['b']) for r in rows})
            yield dict(group=label,arm=arm,birth_pairs=distinct(batch),histories=len(batch),
                       any_seen=sum(r['any_seen'] for r in batch),mutual=sum(r['mutual'] for r in batch),
                       different_birth_pairs=distinct(diff),different_histories=len(diff),
                       **{prefix+k:sum(r[k] for r in rows) for prefix,rows in [('',batch),('diff_',diff)]
                          for k in ('starts','strict','asked','n')})


def report(records):
    for group,seeds in GROUPS.items():
        for prior in ('all','mutual','no_mutual'):
            for training in TRAINING:
                for history in HISTORIES:
                    blocks = []
                    for seed in seeds:
                        pairs = {}
                        for r in records:
                            if r['seed']!=seed:
                                continue
                            values = r['scores'][training,history]
                            fields = ['asked','n','interrupted','censored','starts','strict']
                            metrics = list(values)
                            x = np.array([*[r[k] for k in fields],*values.values()],float)
                            agg = pairs.setdefault((r['a'],r['b']),np.zeros_like(x))
                            if prior=='all' or r['mutual']==(prior=='mutual'):
                                agg += x
                        blocks.append(np.array([pairs[k] for k in sorted(pairs)]))
                    totals = bootstrap(blocks,CFG['bootstrap'])
                    asked,n,interrupted,censored,starts,strict = map(int,totals[0,:6])
                    assert n+interrupted+censored==asked
                    valid = totals[:,1]>0
                    if not n:
                        continue
                    ratios = totals[valid,6:]/totals[valid,1:2]
                    lower,upper = np.percentile(ratios[1:],[2.5,97.5],axis=0)
                    for j,metric in enumerate(metrics):
                        yield dict(group=group,prior=prior,training=training,history=history,
                            metric=metric,asked=asked,n=n,interrupted=interrupted,censored=censored,
                            retained=n/asked,starts=starts,strict=strict,mean=ratios[0,j],
                            lower=lower[j],upper=upper[j],valid_draws=len(ratios)-1)


if __name__=='__main__':
    data = collect()
    csvout(OUT/'b-controls-strata.csv',strata(data))
    csvout(OUT/'b-controls.csv',report(data))
