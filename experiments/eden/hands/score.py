"""004-A. Score the fixed horizon from archived trial logs only."""
import argparse
import csv
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent / 'results' / 'elder'
DAY = 144
BEGIN, CUT, END = 632*DAY, 14*DAY, 21*DAY
ARMS = ('stable', 'replay', 'change')
GROUPS = dict(initial=(12908, 15311, 12307), check=(27019,),
              replication=(26219, 26227, 26303, 26404, 26505, 26606, 26707, 26817, 26918))
SOLO = 12301
METRICS = ('master', 'both', 'turn_delta')


def rate(a, b):
    return a/b if b else ''


def outcome(z, i):
    op, phase, drop = z['op'][i], z['phase'][i], z['drop'][i]
    starts = np.flatnonzero((phase == 0) & (op >= 0))
    correct = op[starts] == z['rule'][i]
    # Pad the right edge. An unfinished last attempt stays in the denominator.
    won = np.r_[drop, False][starts+1]
    interrupted = np.r_[op, -1][starts+1] < 0
    assert len(starts) == 0 or not np.any((~correct | interrupted) & won)
    assert np.array_equal(np.flatnonzero(drop), starts[won]+1)
    result = {}
    for name, lo, hi in (('train', 0, CUT), ('test', CUT, END)):
        mask = (starts >= lo) & (starts < hi)
        ix = starts[mask]
        n = len(ix)
        fields = dict(offers=int((phase[lo:hi] == 0).sum()), attempts=n,
                      correct=int(correct[mask].sum()), successes=int(won[mask].sum()),
                      interrupted=int(interrupted[mask].sum()), drops=int(drop[lo:hi].sum()),
                      eaten=int(z['eat'][i,lo:hi].sum()),
                      first_tick=BEGIN+int(ix[0]) if n else '',
                      first_op=int(op[ix[0]]) if n else '',
                      first_correct=int(correct[mask][0]) if n else '',
                      first_success=int(won[mask][0]) if n else '')
        fields['correct_rate'] = rate(fields['correct'], n)
        fields['success_rate'] = rate(fields['successes'], n)
        result.update({name+'_'+k:v for k,v in fields.items()})
    training = np.flatnonzero(drop[:CUT])
    test = np.flatnonzero(starts >= CUT)[:5]
    slept = bool(len(training) and len(test) and
                 z['sleep'][i,training[0]+1:starts[test[0]]].any())
    hits = starts[test][won[test]]
    days = len(np.unique(hits//DAY))
    reason = next((key for key, failed in (
        ('no_attempt', not len(starts)), ('no_training_drop', not len(training)),
        ('no_test_attempt', not len(test)), ('no_sleep', not slept),
        ('under_five', len(test)<5), ('under_four_hits', len(hits)<4),
        ('one_day', days<2)) if failed), '')
    first = np.flatnonzero(won)
    steps = int(starts[first[0]]+2-starts[0]) if len(first) else 0
    result.update(slept=int(slept), first5_hits=len(hits), first5_days=days,
                  master=int(not reason), reason=reason,
                  first_drop_tick=int(BEGIN+starts[first[0]]+1) if steps else '',
                  attempts_to_drop=int(first[0])+1 if steps else '',
                  minutes_to_drop=steps*10 if steps else '', burn_to_drop=steps*.5 if steps else '',
                  probe_turn=float(z['probe'][i,0]), probe_pull=float(z['probe'][i,1]),
                  probe_other=float(z['probe'][i,2]))
    return result


def read_trial(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k:f[k] for k in ('begin ids mate kind side rule probe op phase drop eat sleep').split()}
    n = len(z['ids'])
    assert int(z['begin']) == BEGIN and len(np.unique(z['ids'])) == n
    for k in ('op','phase','drop','eat','sleep'):
        assert z[k].shape == (n,END)
    for k in ('drop','eat','sleep'):
        assert np.isin(z[k], (0,1)).all()
        z[k] = z[k].astype(bool, copy=False)
    for k in ('op','phase'):
        assert np.isin(z[k], (-1,0,1)).all()
    assert not np.any((z['phase'] < 0) & (z['op'] >= 0))
    assert np.isin(z['rule'], (0,1)).all()
    assert z['probe'].shape == (n,3) and (z['probe'] >= 0).all()
    np.testing.assert_allclose(z['probe'].sum(1), 1, atol=1e-6)
    return z


def cohort(group, seed):
    branches = ('main',) if seed == SOLO else ('main', 'reverse')
    files = {(a,b):OUT/b/'trial'/f'{a}-{seed}.npz' for a in ARMS for b in branches}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    ref = None
    for arm in ARMS:
        logs = {b:read_trial(files[arm,b]) for b in branches}
        main = logs['main']
        ids, mates = main['ids'], main['mate']
        if ref is None:
            ref = ids, mates
        np.testing.assert_array_equal(ids, ref[0])
        np.testing.assert_array_equal(mates, ref[1])
        if seed == SOLO:
            np.testing.assert_array_equal(ids, [609])
        else:
            assert (mates >= 0).all() and (mates != np.arange(len(ids))).all()
            np.testing.assert_array_equal(mates[mates], np.arange(len(ids)))
            for key in ('ids', 'mate', 'kind', 'side'):
                np.testing.assert_array_equal(main[key], logs['reverse'][key])
            np.testing.assert_array_equal(1-main['rule'], logs['reverse']['rule'])
        for i, who in enumerate(ids):
            mate = int(ids[mates[i]]) if seed != SOLO else -1
            rows = [dict(group=group, seed=seed, arm=arm, id=int(who), mate=mate, branch=b,
                         rule=int(z['rule'][i]), kind=int(z['kind'][i]), side=int(z['side'][i]),
                         **outcome(z,i)) for b,z in logs.items()]
            both = delta = ''
            if seed != SOLO:
                turn, pull = sorted(rows, key=lambda r:r['rule'])
                both = turn['master'] * pull['master']
                delta = turn['probe_turn'] - pull['probe_turn']
            for row in rows:
                yield dict(row, both=both, turn_delta=delta)


def interval(rows, population):
    """Resample pair totals and denominators together, including rule subsets."""
    pairs = {}
    for r in population:
        key = min(r['id'],r['mate'])
        pairs.setdefault(r['seed'], {}).setdefault(key, np.zeros(4))
    for r in rows:
        total = pairs[r['seed']][min(r['id'],r['mate'])]
        total += [r[k] for k in METRICS] + [1]
    rng = np.random.default_rng(404013)
    samples = np.zeros((5000,4))
    for seed in sorted(pairs):
        x = np.stack([pairs[seed][i] for i in sorted(pairs[seed])])
        weights = rng.multinomial(len(x), np.full(len(x),1/len(x)), size=5000)
        samples += weights @ x
    valid = samples[samples[:,3]>0]
    lo, hi = np.percentile(valid[:,:3]/valid[:,3:], (2.5,97.5), axis=0)
    return {key+suffix:value for suffix,values in (('_lo',lo),('_hi',hi))
            for key,value in zip(METRICS,values)}


def summarize(group, branch, rule, rows, population=None):
    n = len(rows)
    solo = group == 'solo'
    result = dict(group=group, branch=branch, rule=rule, n=n,
                  births=len({(r['seed'],r['id']) for r in rows}),
                  mastered=sum(r['master'] for r in rows),
                  master_pairs='' if solo else len({(r['seed'],min(r['id'],r['mate']))
                                                     for r in rows if r['master']}),
                  both_count='' if solo else sum(r['both'] for r in rows))
    for k in METRICS:
        result[k] = '' if solo and k != 'master' else np.mean([r[k] for r in rows])
    if not solo:
        result.update(interval(rows, population if population is not None else rows))
    for name in ('train_', 'test_'):
        def total(field):
            return sum(r[name+field] or 0 for r in rows)
        for field in ('offers','attempts','correct','successes','interrupted','drops','eaten',
                      'first_correct','first_success'):
            result[name+field] = total(field)
        tried = sum(r[name+'attempts']>0 for r in rows)
        result[name+'no_attempt'] = n-tried
        result[name+'tried_rate'] = tried/n
        result[name+'any_drop'] = sum(r[name+'drops']>0 for r in rows)
        result[name+'any_eat'] = sum(r[name+'eaten']>0 for r in rows)
        result[name+'first_correct_all'] = total('first_correct')/n
        result[name+'first_success_all'] = total('first_success')/n
        result[name+'first_correct_tried'] = rate(total('first_correct'), tried)
        result[name+'first_success_tried'] = rate(total('first_success'), tried)
        result[name+'correct_rate'] = rate(total('correct'), total('attempts'))
        result[name+'success_rate'] = rate(total('successes'), total('attempts'))
    return result


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(stage):
    groups = ['initial'] if stage == 'initial' else list(GROUPS)
    people = [r for g in groups for seed in GROUPS[g] for r in cohort(g,seed)]
    summary = []
    for group in groups + (['all'] if stage == 'all' else []):
        for branch in ('main','reverse'):
            batch = [r for r in people if (group=='all' or r['group']==group) and r['branch']==branch]
            summary.append(summarize(group,branch,'all',batch))
            if branch == 'main':
                for rule in (0,1):
                    subset = [r for r in batch if r['rule']==rule]
                    summary.append(summarize(group,branch,rule,subset,batch))
    solo = list(cohort('solo',SOLO))
    summary.append(summarize('solo','main','all',solo))
    write(OUT/f'people-{stage}.csv', people+solo)
    write(OUT/f'summary-{stage}.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('initial','all'))
    score(parser.parse_args().stage)
