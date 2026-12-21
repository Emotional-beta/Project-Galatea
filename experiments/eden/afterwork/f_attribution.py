"""At the same doorway, exchange only two earlier contributions to movement counts."""
from collections import defaultdict
import argparse

from f_life import (ROOT, OUT, CFG, GROUPS, ARMS, DAY, STEPS, np, csvout,
                    token, batches, readnp, snapshot, check_snapshot, digest)
from f_analysis import quartet, summary
from workshop import mix, sample

LOCK = OUT/'F-attribution.sha256'
LONG = OUT/'extended'
BEGIN = 800*DAY


def select(z, asleep):
    """Set the first eligible visits before inspecting earlier exposure or choices."""
    seen = set()
    past = defaultdict(list)
    records = {'last': [], 'yesterday': [], 'penultimate': []}
    different = z['marks'][z['home']] != z['marks'][z['guest']]
    assert (np.diff(z['tick']) >= 0).all()
    for j, i in enumerate(z['i']):
        if not different[i] or z['switched'][j]:
            continue
        t, c, v = z['tick'][j], z['cue'][j], z['visit'][j]
        if z['stowed'][j] and v > 0 and (i, v) not in seen:
            seen.add((i, v))
            left, right = past[i, c, 0], past[i, c, 1]
            if left and right:
                a, b = left[-1], right[-1]
                last = max(z['tick'][a], z['tick'][b])
                if (last//DAY < t//DAY and max(z['visit'][a], z['visit'][b]) < v
                        and asleep[i, last-BEGIN+1:t-BEGIN].any()):
                    records['last'].append((j, a, b))
                    if last//DAY == t//DAY-1:
                        records['yesterday'].append((j, a, b))
                    if min(len(left), len(right)) >= 2:
                        records['penultimate'].append((j, left[-2], right[-2]))
        past[i, c, z['condition'][j]].append(j)
    return {k:np.array(v, dtype=int).reshape(-1, 3) for k, v in records.items()}


def exchange(z, triples):
    j, a, b = triples.T
    assert np.all(z['condition'][a] == 0) and np.all(z['condition'][b] == 1)
    for key in ('i', 'cue'):
        np.testing.assert_array_equal(z[key][j], z[key][a])
        np.testing.assert_array_equal(z[key][j], z[key][b])
    prev = z['raw_counts'][j]
    now = z['condition'][j].astype(int)
    A, B = z['action'][a], z['action'][b]
    one = np.eye(6, dtype=np.int32)
    changed = prev.copy()
    rows = np.arange(len(j))
    assert (prev[rows, 0, A] > 0).all() and (prev[rows, 1, B] > 0).all()
    changed[:, 0] += one[B] - one[A]
    changed[:, 1] += one[A] - one[B]
    assert (changed >= 0).all()
    np.testing.assert_array_equal(prev.sum(1), changed.sum(1))
    np.testing.assert_array_equal(prev.sum(2), changed.sum(2))
    # All four movements and idle are available at the door. Turning is out of reach.
    legal = np.tile(np.array([True, True, True, True, False]), (len(j), 1))
    p, q = [mix(z['base'][j], legal, counts[rows, now]) for counts in (prev, changed)]
    np.testing.assert_allclose(p, z['p'][j], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(p[A == B], q[A == B])
    np.testing.assert_allclose(q.sum(1), 1.)
    u = z['u'][j]
    actual, alt = sample(p, u), sample(q, u)
    np.testing.assert_array_equal(actual, z['action'][j])
    np.testing.assert_array_equal(actual != 2, z['next_inside'][j])
    return p, q, actual, alt


def read(name):
    paths = [LONG/'texture'/str(k) for k in (1, 2, 3)]
    z = readnp(LONG/'events'/'texture'/name)
    memory, actions = [], []
    for k, path in enumerate(paths):
        receipt = readnp(path/'receipt'/name)
        phys, fork = path/'physical'/name, path/'fork'/name
        assert digest(phys) == receipt['physical'].item() and digest(fork) == receipt['fork'].item()
        with np.load(phys) as f:
            np.testing.assert_array_equal(z['ids'], f['ids'])
            assert f['begin'] == BEGIN+k*STEPS
            actions.append(f['action'])
        memory.append(readnp(fork))
    for key in ('i', 'tick', 'condition', 'switched', 'stowed', 'cue', 'visit', 'u',
                'action', 'p', 'raw_counts', 'base', 'next_inside'):
        np.testing.assert_array_equal(z[key], np.concatenate([m[key] for m in memory]))
    for key in ('ids', 'marks', 'home', 'guest'):
        for m in memory:
            np.testing.assert_array_equal(z[key], m[key])
    act = np.concatenate(actions, 1)
    np.testing.assert_array_equal(act[z['i'], z['tick']-BEGIN], 22+z['action'])
    return z, act == 13


def analyze(z, asleep, seed, arm):
    records, rows = {}, []
    for label, triples in select(z, asleep).items():
        j, a, b = triples.T
        p, q, action, new = exchange(z, triples)
        i = z['i'][j]
        people = len(z['ids'])
        def total(v):
            return np.bincount(i, weights=v, minlength=people)
        diff = q[:, 2] - p[:, 2]
        flip = (action == 2) != (new == 2)
        n = total(None)
        records[label, 'coverage', 'history'] = dict(n=np.ones(people), opportunities=n,
             any=n>0, zero=n==0, changed=total(action!=new)>0, stay_changed=total(flip)>0)
        records[label, 'reattribute', 'question'] = dict(n=n,
             same_action=total(z['action'][a]==z['action'][b]), stay_diff=total(diff),
             stay_abs=total(abs(diff)), stay_up=total(diff>1e-12), stay_down=total(diff< -1e-12),
             changed=total(action!=new), stay_changed=total(flip),
             only_actual=total(flip & (action!=2)), only_swapped=total(flip & (new!=2)))
        for k, (at, prev0, prev1) in enumerate(triples):
            who = i[k]
            people_at_table = [z['ids'][z[key][who]] for key in ('home', 'guest')]
            rows.append(dict(seed=seed, arm=arm, identity=z['ids'][who], subset=label,
                event=at, tick=z['tick'][at], visit=z['visit'][at], cue=z['cue'][at],
                present=people_at_table[int(z['condition'][at])],
                home=people_at_table[0], home_tick=z['tick'][prev0], home_choice=z['action'][prev0],
                guest=people_at_table[1], guest_tick=z['tick'][prev1], guest_choice=z['action'][prev1],
                draw=z['u'][at], actual=action[k], exchanged=new[k],
                stay=1-p[k,2], alt_stay=1-q[k,2], stay_change=int(flip[k])))
    keys, _, block = quartet(z['ids'], z['home'], records)
    return keys, block, rows


def main(stage):
    if stage == 'plan' and not LOCK.exists():
        snapshot(LOCK, [ROOT/k for k in ('ATTRIBUTION.md', 'f_attribution.py', 'workshop.py',
                         'config.json', 'f_analysis.py', 'extended_life.py')])
    check_snapshot(LOCK)
    if stage == 'plan':
        return
    blocks, arms, details, keys = {}, defaultdict(list), [], None
    for seed, arm in batches(stage):
        z, asleep = read(token(seed, arm))
        labels, part, values = analyze(z, asleep, seed, arm)
        if keys is None:
            keys = labels
        assert keys == labels
        blocks.setdefault(seed, np.zeros_like(part))[:] += part
        arms[seed].append(arm)
        details.extend(values)
    assert all(sorted(a)==sorted(ARMS) for a in arms.values())
    groups = GROUPS if stage == 'all' else {stage: GROUPS[stage]}
    csvout(OUT/f'f-attribution-events-{stage}.csv', details)
    csvout(OUT/f'f-attribution-summary-{stage}.csv',
           (row for g, seeds in groups.items() for row in summary(g, [blocks[s] for s in seeds],
                                    keys, CFG['resamples'], CFG['bootstrap_seed'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'initial', 'all'])
    main(parser.parse_args().stage)
