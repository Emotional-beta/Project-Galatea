"""Frozen forecasts and controlled lamp tests. Run python -B c_analysis.py initial|all."""
import argparse
from c_life import (OUT, SPLIT, CFG, token, GROUPS, ARMS, readnp, csvout, run_jobs, np, save)
import learning

BITS = np.array([1, 2, 4])
MASKS = np.arange(8)
DOSES = (0, 1, 4, 8, 16)
MODELS = learning.MODELS
INDEX = ('test', 'subset', 'condition', 'dose')
DRAWS = 5000


def correct(prob, truth):
    """0.5 is unknown, including in tests with an unlit target."""
    return np.where(truth[..., None], prob > .5, prob < .5)


def totals(mask, **metrics):
    """Reduce all axes except the observer. Keep zeros for missing opportunities."""
    axes = tuple(range(1, mask.ndim))
    result = dict(n=mask.sum(axis=axes))
    for key, value in metrics.items():
        if value.ndim == mask.ndim:
            result[key] = np.where(mask, value, 0).sum(axis=axes, dtype=float)
        else:
            sums = np.where(mask[..., None], value, 0).sum(axis=axes, dtype=float)
            result.update({key+'_'+model: sums[:, j] for j, model in enumerate(MODELS)})
    return result


def frozen(z, split, begin):
    site, cues, outcome = (z[k] for k in ('site', 'cues', 'outcome'))
    train, state = learning.run(site, cues, outcome, split, begin=begin)
    test = np.s_[:, split:]
    # Replaying only the observer's own three-bit recording must reproduce every
    # answer. The actor identity and physical wiring never enter the estimator.
    replay, unchanged = learning.run(site[test], cues[test], np.full_like(outcome[test], -1),
                                     0, initial=state, begin=begin+split)
    for k in state:
        np.testing.assert_array_equal(state[k], unchanged[k])
    np.testing.assert_array_equal(replay['prob'], train['prob'][test])
    np.testing.assert_array_equal(train['learned'], (outcome[:, :split-1] >= 0).sum(1))
    return dict(**state, learned=train['learned'], prob=replay['prob'], models=np.array(MODELS),
                ids=z['ids'], begin=begin, split=split)


def natural(z, prob, split):
    site, cues, y = (z[k][:, split:] for k in ('site', 'cues', 'outcome'))
    mate = z['mate']
    connected_site = site ^ (z['side'] ^ z['side'][mate])[:, None]
    high = (site == z['high'][:, None]) & (connected_site == z['high'][mate, None])
    asked = site >= 0
    valid = y >= 0
    np.testing.assert_array_equal(prob[..., 0] >= 0, asked)
    np.testing.assert_array_equal(valid[:, :-1], asked[:, :-1] & (site[:, :-1] == site[:, 1:]))
    assert not valid[:, -1].any()
    r, t = np.nonzero(valid)
    np.testing.assert_array_equal(y[r,t], (z['wiring'][r,site[r,t]] & cues[r,t]) != 0)
    loss = (prob.astype(float)-y[..., None])**2
    gain = loss[..., MODELS.index('no_far')]-loss[..., MODELS.index('full')]
    output = {}
    for label, mask in [('all', asked), ('high_both', high), ('other', ~high),
                        ('far_active', (cues & 2) != 0), ('far_only', cues == 2)]:
        picked = asked & mask
        item = totals(picked & valid, brier=loss, gain=gain, lit=y)
        censored = picked[:, -1].astype(int)
        item.update(asked=picked.sum(1), censored=censored,
                    interrupted=picked.sum(1)-censored-item['n'])
        output['natural', label, 'frozen', 0] = item
    return output


def controlled(state, wiring):
    """All personal lamps. Removal is scored per active input of a lit scene."""
    prob = learning.predict(state)
    seen = state['counts'].sum(-1) > 0
    lit = (wiring[..., None] & MASKS) != 0
    hit = correct(prob, lit)
    results = {}
    for name, masks in [('singles', BITS), ('grid', MASKS)]:
        known = seen[..., masks].all(-1)
        for label, mask in [('all', np.ones_like(known)), ('evidence', known)]:
            results[name, label, 'end', 0] = totals(
                mask, joint=hit[:, :, masks].all(2), coverage=known,
                accuracy=hit[:, :, masks].mean(2), unknown=(prob[:, :, masks] == .5).mean(2))
    # Remove one active bit. Inactive bits cannot be removed.
    scene, bit = np.nonzero((MASKS[:, None] & BITS) != 0)
    after = scene ^ BITS[bit]
    original, post = lit[..., scene], lit[..., after]
    evidence = seen[..., scene] & seen[..., after]
    before_ok, after_ok = hit[:, :, scene], hit[:, :, after]
    for label, keep in [('all', np.ones_like(original)), ('evidence', evidence)]:
        connected = (wiring[..., None] & BITS[bit]) != 0
        for condition, selected in [('necessary', ~post), ('redundant', post & connected),
                                    ('inactive_wire', ~connected)]:
            mask = keep & original & selected
            results['removal', label, condition, 0] = totals(
                mask, accuracy=after_ok, joint=before_ok & after_ok,
                coverage=evidence, unknown=prob[:, :, after] == .5)
    return results, prob


def update_grid(state, wiring, begin):
    """Independent continuations of each lamp. A blank last slot reveals the last label."""
    n = len(wiring)
    enabled = (wiring & 2) != 0
    shape = (2, len(DOSES), n, 2, 8, len(MODELS))
    grid = np.empty(shape, 'f4')
    grid[:, 0] = learning.predict(state)
    for condition in range(2):  # 0 cut, 1 still connected
        for j, dose in enumerate(DOSES[1:], 1):
            for s in range(2):
                site = np.full((n, dose+1), -1, 'i1')
                site[enabled[:, s], :-1] = s
                cues = np.where(site >= 0, 2, -1).astype('i1')
                answer = np.where(site >= 0, condition, -1).astype('i1')
                log, branch = learning.run(site, cues, answer, dose+1, state, begin=begin)
                np.testing.assert_array_equal(log['learned'], dose*enabled[:, s])
                grid[condition, j, :, s] = learning.predict(branch)[:, s]
    return grid


def updates(state, wiring, grid):
    enabled = (wiring & 2) != 0
    evidence = state['counts'][:, :, 2].sum(-1) > 0
    truth = (wiring[..., None] & MASKS) != 0
    disconnected = ((wiring[..., None] & ~2) & MASKS) != 0
    other = MASKS != 2
    changes = truth != disconnected
    results = {}
    for condition, target in enumerate((disconnected, truth)):
        label = ('cut', 'connected')[condition]
        for j, dose in enumerate(DOSES):
            prob = grid[condition, j]
            hit = correct(prob, target)
            for name, keep in [('far_only', MASKS == 2),
                               ('other_change', other & changes),
                               ('other_same', other & ~changes)]:
                for subset, lamps in [('all', enabled), ('evidence', enabled & evidence)]:
                    mask = lamps[..., None] & keep
                    results[name, subset, label, dose] = totals(
                        mask, accuracy=hit, p=prob, unknown=prob == .5)
    return results


def collect(job):
    seed, arm = job
    name = token(seed, arm)
    with np.load(OUT/'raw'/name) as file:
        z = {k: file[k] for k in ('ids','begin','a','mate','side','high','site','cues',
                                    'outcome','wiring','hit','reach')}
    lamps = readnp(OUT/'lamps'/name)
    for key in ('ids', 'wiring'):
        np.testing.assert_array_equal(z[key], lamps[key])
    state = {k: lamps[k] for k in learning.empty(0)}
    np.testing.assert_array_equal(state['counts'].sum((1, 2, 3)), (z['outcome'] >= 0).sum(1))
    wire = z['wiring']
    assert np.isin(wire, [3, 5, 6]).all()
    frozen_log = frozen(z, SPLIT, int(z['begin']))
    results = natural(z, frozen_log['prob'], SPLIT)
    checks, end_prob = controlled(state, wire)
    results.update(checks)
    assert CFG['cut_observations'] == DOSES[-1]
    grid = update_grid(state, wire, int(lamps['tick']))
    results.update(updates(state, wire, grid))
    save(OUT/'branches'/name, **frozen_log, end_prob=end_prob, update_prob=grid,
         doses=np.array(DOSES), conditions=np.array(['cut', 'connected']), wiring=wire)
    a = np.flatnonzero(z['a'])
    b = z['mate'][a]
    np.testing.assert_array_equal(np.sort(np.r_[a,b]), np.arange(len(z['ids'])))
    # One row per birth pair for every test, retaining observers with zero questions.
    results['use','all','whole',0] = totals(z['reach'], hit=z['hit'])
    pairs = np.column_stack([z['ids'][a], z['ids'][b]])
    order = pairs[:, 0].argsort()
    columns, values = [], []
    for key, record in results.items():
        for metric, x in record.items():
            columns.append((*key, metric))
            values.append(x[a]+x[b])
    return pairs[order], columns, np.column_stack(values)[order]


def bootstrap(blocks, draws=DRAWS):
    """One multiplicity for all scores and denominators of the same birth pair."""
    rng = np.random.default_rng(303204)
    sums = np.zeros((draws+1, blocks[0].shape[1]))
    for block in blocks:
        sums[0] += block.sum(0)
        n = len(block)
        # Sparse columns (e.g. no training evidence) often vanish in a whole batch.
        keep = np.flatnonzero(block.any(0))
        data = block[:, keep]
        for start in range(1, draws+1, 500):
            part = sums[start:start+500]
            weights = rng.multinomial(n, np.full(n, 1/n), size=len(part))
            part[:, keep] += weights @ data
    return sums


def summary(group, blocks, columns, draws=DRAWS):
    sums = bootstrap(blocks, draws)
    index = {key: i for i, key in enumerate(columns)}
    for j, (*key, metric) in enumerate(columns):
        if metric in ('n', 'asked', 'censored', 'interrupted'):
            continue
        counts = sums[:, index[(*key, 'n')]]
        valid = counts > 0
        rates = sums[valid, j]/counts[valid]
        lo, hi = np.percentile(rates[1:], [2.5, 97.5]) if len(rates)>1 else ('','')
        row = dict(group=group, **dict(zip(INDEX, key)), metric=metric,
                   pairs=sum(map(len,blocks)), n=int(counts[0]), total=sums[0,j],
                   mean=rates[0] if len(rates) else '', lower=lo, upper=hi,
                   valid_draws=max(0, len(rates)-1))
        for field in ('asked', 'interrupted', 'censored'):
            k = index.get((*key, field))
            row[field] = int(sums[0,k]) if k is not None else ''
        yield row


def main(stage):
    jobs = [(seed, arm) for seed in GROUPS[stage] for arm in ARMS]
    batches = run_jobs(collect, jobs)
    columns = batches[0][1]
    keys = ['_'.join(map(str, k)) for k in columns]
    assert len(set(keys)) == len(keys)
    blocks, ids = {}, {}
    for (seed, arm), (pairs, labels, values) in zip(jobs, batches):
        assert columns == labels
        np.testing.assert_array_equal(ids.setdefault(seed, pairs), pairs)
        blocks.setdefault(seed, np.zeros_like(values))[:] += values
    csvout(OUT/f'c-pairs-{stage}.csv',
           (dict(seed=seed, arm=arm, a=a, b=b, **dict(zip(keys, scores)))
            for (seed, arm), (pairs, _, values) in zip(jobs, batches)
            for (a,b), scores in zip(pairs, values)))
    groups = GROUPS if stage == 'all' else {stage: GROUPS[stage]}
    csvout(OUT/f'c-summary-{stage}.csv', (row for group, seeds in groups.items()
           for row in summary(group, [blocks[s] for s in seeds], columns)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    main(parser.parse_args().stage)
