"""003-E additional ownership check on the same natural test observations."""
import argparse

import numpy as np
import cues
from e_analysis import first_equal, summarize, MODES

MODELS = ('net', 'count', 'book', 'blend')


def direction(train, test, cond, y):
    """Per-person rate differences, home minus guest. Missing rates stay missing."""
    diff = {}
    for name, mask in (('train', train), ('test', test)):
        rate = []
        for k in (0,1):
            chosen = mask & (cond == k)
            n = chosen.sum(1)
            rate.append(np.divide(np.where(chosen, y, 0).sum(1), n,
                                  out=np.full(len(y), np.nan), where=n>0))
        diff[name] = rate[0]-rate[1]
    a, b = diff.values()
    known = np.isfinite(a+b)
    aligned = a*b
    flags = dict(n=known, same=aligned>0, opposite=aligned<0, train_tie=known & (a==0),
                 test_tie=known & (b==0), both_tie=known & (a==0) & (b==0))
    return diff, flags


def score(data, split, mode):
    tick, mark, scene, y, cond = (data[k] for k in ('tick','mark','scene','y','condition'))
    home, guest = (data['marks'][data[key]] for key in ('home','guest'))
    active = mark >= 0
    assert np.isin(cond[active], [0,1]).all()
    np.testing.assert_array_equal(mark[active], np.where(cond==0, home[:,None], guest[:,None])[active])
    valid = active & (y>=0)
    train, test = valid & (tick<split), valid & (tick>=split)
    if mode == 'equal':
        train = first_equal(train, cond)
        test = first_equal(test, cond) & train.any(1)[:,None]
    elif mode != 'full':
        raise ValueError(mode)
    log, state = cues.run(tick, mark, scene, y, learn=train)
    merged, _ = cues.run(tick, np.where(active,0,-1), scene, y, learn=train)
    row, col = np.nonzero(test)
    alternate = np.where(cond==0, guest[:,None], home[:,None])
    swapped = cues.predict(state, np.where(test, alternate, -1), scene)[row,col].astype(float)
    actual = log['prob'][row,col].astype(float)
    one = merged['prob'][row,col].astype(float)
    np.testing.assert_array_equal(actual[:,cues.MODELS.index('blind')], one[:,cues.MODELS.index('blind')])
    collision = home == guest
    same = collision[row]
    np.testing.assert_array_equal(actual[same], swapped[same])
    np.testing.assert_array_equal(actual[same], one[same])
    # Average probabilities before squaring. The estimate is a mixture of guesses.
    label = y[row,col,None]
    raw, alt, avg, pooled = [(p-label)**2 for p in (actual, swapped, (actual+swapped)*.5, one)]
    blind = raw[:,cues.MODELS.index('blind')]
    losses = dict(blind=blind, generic_gain=blind-pooled[:,cues.MODELS.index('net')],
                  original_gain=blind-raw[:,cues.MODELS.index('net')])
    for model in MODELS:
        k = cues.MODELS.index(model)
        for suffix, v in [('actual',raw), ('swapped',alt), ('average',avg), ('merged',pooled),
                          ('average_gain',avg-raw), ('swap_gain',alt-raw), ('merged_gain',pooled-raw)]:
            losses[model+'_'+suffix] = v[:,k]
    sums = dict(n=test.sum(1))
    sums.update({key:np.bincount(row, weights=x, minlength=len(tick)) for key,x in losses.items()})
    diff, flags = direction(train, test, cond, y)
    return collision, sums, diff, flags


def aggregate(data, split):
    ids, group = data['ids'], data['group']
    order = np.argsort(ids)
    np.testing.assert_array_equal(group[order], np.repeat(ids[order][::4],4))
    for key in ('home','guest'):
        p = data[key]
        np.testing.assert_array_equal(p[p], np.arange(len(ids)))
        np.testing.assert_array_equal(group[p], group)
    assert (data['home'] != data['guest']).all()
    records = dict(identity=ids, quartet=group, home=ids[data['home']], guest=ids[data['guest']])
    columns, totals = [], []
    for mode in MODES:
        collision, sums, diff, flags = score(data,split,mode)
        records['same_mark'] = collision.astype(int)
        for k,v in sums.items():
            records[mode+'_'+k] = v
        for k,v in diff.items():
            records[mode+'_'+k+'_diff'] = v
        for subset, mask in [('all',np.ones(len(ids), bool)), ('same_mark',collision),
                             ('distinct',~collision)]:
            for weight, values in [('question',sums), ('observer',sums), ('direction',flags)]:
                for k,v in values.items():
                    if weight == 'observer':
                        v = v / np.maximum(1,sums['n'])
                    columns.append((mode,subset,weight,k))
                    totals.append(np.where(mask,v,0))
    grouped = np.column_stack(totals)[order].reshape(-1,4,len(columns)).sum(1)
    rows = [{k:v[i] if np.isfinite(v[i]) else '' for k,v in records.items()} for i in order]
    return columns, grouped, rows


def main(stage):
    from e_life import OUT, DAY, CFG, ARMS, GROUPS, csvout, token
    observers, batches = [], {}
    for seed in GROUPS[stage]:
        roster = None
        for arm in ARMS:
            with np.load(OUT/'events'/'guest'/token(seed, arm)) as z:
                data = dict(z)
            columns, grouped, rows = aggregate(data, (CFG['start']+CFG['training_days'])*DAY)
            current = [(r['identity'], r['quartet'], r['home'], r['guest']) for r in rows]
            assert roster is None or roster == current
            roster = current
            observers.extend(dict(seed=seed, arm=arm, **r) for r in rows)
            batches.setdefault(seed,np.zeros_like(grouped))[:] += grouped
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'e-specific-observers-{stage}.csv', observers)
    csvout(OUT/f'e-specific-{stage}.csv', (r for group, seeds in groups.items()
           for r in summarize(group, [batches[s] for s in seeds], columns,
                              CFG['resamples'], CFG['bootstrap_seed'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    main(parser.parse_args().stage)
