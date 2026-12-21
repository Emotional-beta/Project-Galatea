"""Natural guest observations only. Run python -B e_analysis.py initial|all.

e-natural-observers holds counts and error sums, one row per person/arm.
e-natural-coverage counts opportunities, including zero-opportunity histories.
e-natural is the scored comparison. Primary row: equal/all/question/gain_net.
"""
import argparse

import numpy as np

import cues

GAINS = dict(gain_net=('blind','net'), gain_last=('last_any','last'),
             gain_count=('scene','count'), gain_book=('scene','book'),
             gain_blend=('blind','blend'), blend_over_count=('count','blend'),
             blend_over_last=('last','blend'), blend_over_net=('net','blend'))
METRICS = (*cues.MODELS, *GAINS, 'positive', 'recalled', 'exact_recalled')
MODES = ('equal','full')


def first_equal(mask, condition):
    home, guest = mask & (condition == 0), mask & (condition == 1)
    limit = np.minimum(home.sum(1), guest.sum(1))[:,None]
    return ((home & (home.cumsum(1) <= limit)) |
            (guest & (guest.cumsum(1) <= limit)))


def score(events, split):
    """Split at absolute tick. Use the roster only for selection and reporting."""
    tick, mark, scene, y, cond = (events[k] for k in ('tick','mark','scene','y','condition'))
    visible = mark >= 0
    assert np.isin(cond[visible], [0,1]).all()
    home, guest = (events['marks'][events[k]] for k in ('home','guest'))
    expected = np.where(cond == 0, home[:,None], guest[:,None])
    np.testing.assert_array_equal(mark[visible], expected[visible])
    valid = visible & (y >= 0)
    train, test = valid & (tick < split), valid & (tick >= split)
    counts = {}
    for phase, mask in [('train', train), ('test', test)]:
        for k, name in enumerate(('home','guest')):
            counts[phase+'_'+name] = (mask & (cond == k)).sum(1)
    minimum = np.minimum.reduce(list(counts.values()))
    n_home = counts['train_home']+counts['test_home']
    n_guest = counts['train_guest']+counts['test_guest']
    counts.update(zero=n_home+n_guest == 0, one_partner=(n_home>0) ^ (n_guest>0),
                  no_train_pair=(counts['train_home']==0) | (counts['train_guest']==0),
                  no_test_pair=(counts['test_home']==0) | (counts['test_guest']==0),
                  no_test=~test.any(1), comparable=minimum>0, minimum_one=minimum==1,
                  minimum_2_4=(minimum>=2) & (minimum<=4), minimum_5_plus=minimum>=5,
                  collision=home==guest, collision_comparable=(home==guest) & (minimum>0))
    scores = {}
    for mode in MODES:
        learn, selected = train, test
        if mode == 'equal':
            learn = first_equal(train, cond)
            selected = first_equal(test, cond) & (minimum[:,None]>0)
        log, _ = cues.run(tick, mark, scene, y, learn=learn)
        np.testing.assert_array_equal(log['learned'], learn.sum(1))
        row, t = np.nonzero(selected)
        loss = (log['prob'][row,t].astype(float)-y[row,t,None])**2
        values = dict(zip(cues.MODELS, loss.T))
        for key, (base, model) in GAINS.items():
            values[key] = values[base]-values[model]
        values.update(positive=y[row,t], recalled=log['recall'][row,t]>=0,
                      exact_recalled=log['exact_tick'][row,t]>=0)
        total = np.zeros((len(tick), 1+len(METRICS)))
        total[:,0] = selected.sum(1)
        np.add.at(total[:,1:], row, np.column_stack([values[k] for k in METRICS]))
        scores[mode] = total
    counts['excluded'] = events.get('excluded', np.zeros(len(mark), int))
    return counts, scores


def collect(seed, arm):
    from e_life import OUT, DAY, CFG
    name = f'{arm}-{seed}.npz'
    with np.load(OUT/'events'/'guest'/name) as z:
        events = {k:z[k] for k in ('tick','mark','scene','y','condition','ids',
                                   'home','guest','marks','group')}
        if 'excluded' in z:
            events['excluded'] = z['excluded']
    counts, scores = score(events, (CFG['start']+CFG['training_days'])*DAY)
    ids, group = events['ids'], events['group']
    order = np.argsort(ids)
    np.testing.assert_array_equal(group[order], np.repeat(ids[order][::4], 4))
    for key in ('home','guest'):
        partner = events[key]
        np.testing.assert_array_equal(group[partner], group)
        np.testing.assert_array_equal(partner[partner], np.arange(len(ids)))
    assert (events['home'] != events['guest']).all()
    result = dict(identity=ids, quartet=group, home=ids[events['home']], guest=ids[events['guest']])
    result.update({k:v.astype(int) for k,v in counts.items()})
    for mode, total in scores.items():
        result[mode+'_n'] = total[:,0].astype(int)
        for j, key in enumerate(METRICS):
            result[mode+'_'+key+'_sum'] = total[:,j+1]
    rows = [dict(seed=seed, arm=arm, **{k:v[i] for k,v in result.items()}) for i in order]
    return rows, counts, scores, order


def blocks(counts, scores, order):
    """Add the four observers before resampling. Bind all conditions in one matrix."""
    n = len(order)
    columns = []
    values = []
    for name, mask in [('all', np.ones(n, bool)), ('same_mark', counts['collision']),
                       ('distinct', ~counts['collision'])]:
        for metric, x in counts.items():
            columns.append(('coverage', name, 'history', metric))
            values.append(np.where(mask, x, 0))
        columns.append(('coverage', name, 'history', 'n'))
        values.append(mask)
        for mode, data in scores.items():
            selected = mask & (data[:,0]>0)
            for weight in ('question','observer'):
                part = np.where(selected[:,None], data, 0.)
                if weight == 'observer':
                    part /= np.maximum(data[:,:1], 1.)
                columns.extend((mode, name, weight, k) for k in ('n',*METRICS))
                values.extend(part.T)
    grouped = np.column_stack(values)[order].reshape(-1,4,len(columns)).sum(1)
    return columns, grouped


def summarize(group, batches, columns, draws, seed):
    rng = np.random.default_rng(seed)
    stats = np.zeros((draws+1, len(columns)))
    for batch in batches:
        stats[0] += batch.sum(0)
        n = len(batch)
        for start in range(1, draws+1, 500):
            part = stats[start:start+500]
            part += rng.multinomial(n, np.full(n, 1/n), size=len(part)) @ batch
    index = {key:i for i,key in enumerate(columns)}
    for j, (mode, subset, weight, metric) in enumerate(columns):
        if metric == 'n':
            continue
        den = stats[:, index[mode,subset,weight,'n']]
        keep = den > 0
        rates = stats[keep, j] / den[keep]
        lo, hi = np.percentile(rates[1:], [2.5,97.5]) if len(rates)>1 else ('','')
        yield dict(group=group, quartets=sum(map(len,batches)), mode=mode, subset=subset,
                   weight=weight, metric=metric, total=stats[0,j], n=int(den[0]),
                   mean=rates[0] if len(rates) else '', lower=lo, upper=hi,
                   valid_draws=max(0,len(rates)-1))


def main(stage):
    from e_life import OUT, CFG, EXAMPLE
    from d_life import ARMS, GROUPS, csvout
    observers, by_seed = [], {}
    for seed in GROUPS[stage]:
        assert seed != EXAMPLE
        roster = None
        for arm in ARMS:
            rows, counts, scores, order = collect(seed, arm)
            observers.extend(rows)
            current = [(r['identity'], r['quartet'], r['home'], r['guest']) for r in rows]
            if roster is not None:
                assert roster == current
            roster = current
            columns, values = blocks(counts, scores, order)
            by_seed.setdefault(seed, np.zeros_like(values))[:] += values
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    rows = [row for group, seeds in groups.items() for row in summarize(
        group, [by_seed[s] for s in seeds], columns, CFG['resamples'], CFG['bootstrap_seed'])]
    csvout(OUT/f'e-natural-observers-{stage}.csv', observers)
    csvout(OUT/f'e-natural-coverage-{stage}.csv', (r for r in rows if r['mode']=='coverage'))
    csvout(OUT/f'e-natural-{stage}.csv', (r for r in rows if r['mode']!='coverage'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    main(parser.parse_args().stage)

