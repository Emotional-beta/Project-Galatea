"""003-F section 1. Doorway events only. Run python -B f_analysis.py initial|all."""
import argparse
import numpy as np

MINIMUM = 100
EPS = 1e-12
FIELDS = ('ids','mate','slot','seen','cue','free','near','stowed','remaining','table_side',
          'intent','hidden','device')


def sample(prob, u):
    return (prob[:, :-1].cumsum(1) < u[:,None]).sum(1)


def outcomes(prob, act, table):
    rows = np.arange(len(act))
    return dict(stay=(1-prob[:,2], act != 2), exit=(prob[:,2], act == 2),
                idle=(prob[:,5], act == 5), deeper=(prob[:,3], act == 3),
                table=(prob[rows,table], act == table),
                aisle=(prob[rows,1-table], act == 1-table))


def measure(z, forks):
    """Observer totals. Comparisons are familiar minus the fixed-draw control."""
    np.testing.assert_array_equal(z['ids'], forks['ids'])
    i,j = forks['i'], forks['j']
    n = len(z['ids'])
    free = z['free']
    door = free & (z['slot']==1)
    seen = door & z['seen']
    ask = seen & z['near'][z['mate']]
    np.testing.assert_array_equal(np.sort(np.ravel_multi_index((i,j),ask.shape)), np.flatnonzero(ask))
    np.testing.assert_array_equal(z['cue'][i,j], 5-z['slot'][z['mate'][i],j])
    assert not (z['stowed'] & (z['remaining']==0)).any()
    p, u = forks['p'], forks['u']
    actual = z['intent'][i,j]
    np.testing.assert_array_equal(actual, sample(p, u))
    np.testing.assert_array_equal(z['device'], z['intent'])
    np.testing.assert_array_equal(z['hidden'][i,j], sample(forks['absent'],u))
    # Same visible coordinates and texture select the same personal counts.
    controls = dict(new=forks['base'], absent=forks['absent'], device=forks.get('device',p))
    np.testing.assert_array_equal(controls['device'], p)
    for dist in (p, *controls.values()):
        assert dist.shape == (len(i),6) and (dist >= 0).all() and (dist[:,4]==0).all()
        np.testing.assert_allclose(dist.sum(1), 1)
    assert np.isin(z['table_side'], [-1,1]).all()
    table = (z['table_side'][i]>0).astype(int)
    original = outcomes(p, actual, table)
    out = {}
    for category, mask in [('all', np.ones_like(free)), ('stowed', z['stowed']),
                           ('occupied', ~z['stowed'] & (z['remaining']>0)),
                           ('available', z['remaining']==0)]:
        keep = mask[i,j]
        def total(values):
            return np.bincount(i[keep], weights=values[keep], minlength=n)
        counts = np.bincount(i[keep], minlength=n)
        any_ask = counts>0
        funnel = dict(n=np.ones(n,int), ticks=mask.sum(1), free=(mask & free).sum(1),
                      door=(mask & door).sum(1), seen=(mask & seen).sum(1),
                      opportunities=counts, any=any_ask, zero=~any_ask)
        out[category,'coverage','history'] = funnel
        baseline = dict(n=counts)
        for key,(prob,chosen) in original.items():
            baseline[key+'_p'] = total(prob)
            baseline[key+'_actual'] = total(chosen)
        out[category,'familiar','question'] = baseline
        for control, dist in controls.items():
            action = sample(dist,u)
            changed = actual != action
            reading = dict(n=counts, changed=total(changed))
            alt = outcomes(dist, action, table)
            for key, (prob, chosen) in original.items():
                q, other = alt[key]
                delta = prob-q
                reading[key+'_p_diff'] = total(delta)
                reading[key+'_p_abs'] = total(abs(delta))
                reading[key+'_actual_diff'] = total(chosen.astype(int)-other)
                reading[key+'_changed'] = total(chosen != other)
                if key == 'stay':
                    reading.update(stay_p_up=total(delta>EPS), stay_p_down=total(delta < -EPS),
                                   stay_only_familiar=total(chosen & ~other),
                                   stay_only_control=total(other & ~chosen))
            out[category,control,'question'] = reading
            net = reading['stay_p_diff']
            out[category,control,'exposed'] = dict(
                n=any_ask, changed=reading['changed']>0, never_changed=any_ask & (reading['changed']==0),
                stay_never_changed=any_ask & (reading['stay_changed']==0),
                stay_changed=reading['stay_changed']>0,
                stay_positive=net>EPS*counts, stay_negative=net < -EPS*counts,
                stay_flat=any_ask & (abs(net)<=EPS*counts),
                stay_only_familiar=reading['stay_only_familiar']>0,
                stay_only_control=reading['stay_only_control']>0,
                mean_stay_diff=net/np.maximum(counts,1),
                abs_mean_stay_diff=abs(net)/np.maximum(counts,1))
    return out


def quartet(ids, mate, out):
    order = np.argsort(ids)
    assert len(np.unique(ids)) == len(ids) and len(ids)%4 == 0
    np.testing.assert_array_equal(mate[order], order.reshape(-1,2)[:,::-1].ravel())
    keys, vectors = [], []
    for key, metrics in out.items():
        for metric, x in metrics.items():
            keys.append((*key, metric))
            vectors.append(x)
    matrix = np.column_stack(vectors)[order]
    return keys, matrix, matrix.reshape(-1,4,len(keys)).sum(1)


def summary(group, blocks, keys, draws, seed):
    rng = np.random.default_rng(seed)
    stats = np.zeros((draws+1,len(keys)))
    for block in blocks:
        stats[0] += block.sum(0)
        n = len(block)
        for j in range(1,draws+1,500):
            part = stats[j:j+500]
            part += rng.multinomial(n, np.full(n,1/n), size=len(part)) @ block
    idx = {key:k for k,key in enumerate(keys)}
    for j,(subset,control,weight,metric) in enumerate(keys):
        if metric=='n':
            continue
        opportunities = int(stats[0,idx[subset,'coverage','history','opportunities']])
        den = stats[:,idx[subset,control,weight,'n']]
        keep = den>0
        ratios = stats[keep,j]/den[keep]
        lo, hi = np.percentile(ratios[1:],[2.5,97.5]) if len(ratios)>1 else ('','')
        yield dict(group=group, quartets=sum(map(len,blocks)), subset=subset,
                   control=control, weight=weight, metric=metric,
                   opportunities=opportunities, sparse=int(opportunities<MINIMUM),
                   n=int(den[0]), total=stats[0,j], mean=ratios[0] if len(ratios) else '',
                   lower=lo, upper=hi, valid_draws=max(0,len(ratios)-1))


def main(stage):
    from f_life import OUT, CFG, batches, GROUPS, ARMS, token, DAY, csvout
    by_seed, ids, arms, histories = {}, {}, {}, []
    for seed, arm in batches(stage):
        name = token(seed,arm)
        with np.load(OUT/'raw'/'main'/name) as z:
            raw = {k:z[k] for k in FIELDS}
        with np.load(OUT/'forks'/name) as f:
            out = measure(raw,dict(f))
        assert raw['free'].shape[1]==DAY*CFG['days']
        keys, matrix, block = quartet(raw['ids'],raw['mate'],out)
        ordered = np.sort(raw['ids'])
        np.testing.assert_array_equal(ids.setdefault(seed,ordered),ordered)
        arms.setdefault(seed,[]).append(arm)
        by_seed.setdefault(seed,np.zeros_like(block))[:] += block
        histories.append((seed,arm,ordered,matrix))
    assert all(sorted(values)==sorted(ARMS) for values in arms.values())
    fields = ['_'.join(k) for k in keys]
    csvout(OUT/f'f-natural-observers-{stage}.csv',
           (dict(seed=seed,arm=arm,identity=ordered[i],quartet=ordered[i//4*4],
                 **dict(zip(fields,row))) for seed,arm,ordered,matrix in histories
            for i,row in enumerate(matrix)))
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'f-natural-{stage}.csv',
           (row for group,seeds in groups.items() for row in summary(group,
            [by_seed[s] for s in seeds],keys,CFG['resamples'],CFG['bootstrap_seed'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    main(parser.parse_args().stage)
