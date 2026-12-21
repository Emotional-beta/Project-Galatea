"""Separate changes in stay probability from a shift in the location of the exit interval."""
import csv
from collections import defaultdict

from f_attribution import (OUT, LONG, LOCK, np, csvout, token, batches, readnp, exchange,
                           check_snapshot, GROUPS)
from workshop import sample


def intervals(p, q):
    """Fixed category order is left, right, exit, inside, turn (unavailable), idle."""
    left, right = p[:, :2].sum(1), q[:, :2].sum(1)
    end, other = left + p[:, 2], right + q[:, 2]
    overlap = np.maximum(0., np.minimum(end, other) - np.maximum(left, right))
    fixed_order = np.maximum(0., p[:, 2] + q[:, 2] - 2*overlap)
    minimum = np.abs(p[:, 2] - q[:, 2])
    assert np.all(fixed_order + 1e-12 >= minimum) and np.all(fixed_order <= 1+1e-12)
    return minimum, fixed_order


def tally(p, q, u):
    minimal, expected = intervals(p, q)
    actual, alt = sample(p, u), sample(q, u)
    changed = (actual == 2) != (alt == 2)
    effect = minimal > 1e-12
    return dict(n=len(u), any_choice=(actual!=alt).sum(), stay_probability=effect.sum(),
                stay_action=changed.sum(), both=(changed & effect).sum(),
                only_interval=(changed & ~effect).sum(), only_probability=(~changed & effect).sum(),
                neither=(~changed & ~effect).sum(), abs_difference=minimal.sum(),
                expected_flips=expected.sum())


def at_door(z):
    i, v, t = z['i'], z['visit'], z['tick']
    eligible = (v>0) & z['stowed'] & ~z['switched']
    q = np.flatnonzero(eligible)
    q = q[np.lexsort((t[q], v[q], i[q]))]
    first = q[np.r_[True, (i[q[1:]] != i[q[:-1]]) | (v[q[1:]] != v[q[:-1]])]] if len(q) else q
    seen_both = (z['raw_counts'].sum(2)>0).all(1)
    distinct = z['marks'][z['home']] != z['marks'][z['guest']]
    return first[seen_both[first] & distinct[i[first]]]


def analyze(seed, arm, rows):
    z = readnp(LONG/'events'/'texture'/token(seed, arm))
    first = at_door(z)
    by_event = {(i,t):k for k,(i,t) in enumerate(zip(z['i'], z['tick']))}
    assert len(by_event) == len(z['i'])
    out = dict(appearance=tally(z['p'][first], z['swapped'][first], z['u'][first]))
    for label in ('last', 'penultimate', 'yesterday'):
        records = [r for r in rows if r['subset']==label]
        j = np.array([int(r['event']) for r in records], dtype=int)
        assert np.isin(j, first).all()
        def earlier(key):
            return [by_event[i,int(r[key])] for i,r in zip(z['i'][j], records)]
        triples = np.column_stack((j,earlier('home_tick'),earlier('guest_tick'))).astype(int)
        p,q,actual,alt = exchange(z, triples)
        np.testing.assert_array_equal(actual, [int(r['actual']) for r in records])
        np.testing.assert_array_equal(alt, [int(r['exchanged']) for r in records])
        np.testing.assert_allclose(1-q[:,2], [float(r['alt_stay']) for r in records], atol=1e-12)
        out[label] = tally(p, q, z['u'][j])
    return out


def main():
    check_snapshot(LOCK)
    detail = defaultdict(list)
    with (OUT/'f-attribution-events-all.csv').open(encoding='utf-8-sig',newline='') as file:
        for r in csv.DictReader(file):
            detail[int(r['seed']),r['arm']].append(r)
    jobs = batches('all')
    reports = {job:analyze(*job, detail[job]) for job in jobs}
    rows = []
    for group,seeds in GROUPS.items():
        for label in ('appearance','last','penultimate','yesterday'):
            data = [m[label] for (seed,arm),m in reports.items() if seed in seeds]
            total = {k:sum(r[k] for r in data) for k in data[0]}
            n = total['n']
            assert total['both']+total['only_interval']+total['only_probability']+total['neither']==n
            rows.append(dict(group=group,subset=label,**total,
                 mean_abs=total['abs_difference']/n if n else '',
                 mean_ordered=total['expected_flips']/n if n else ''))
    csvout(OUT/'f-draw-summary.csv',rows)


if __name__=='__main__':
    main()
