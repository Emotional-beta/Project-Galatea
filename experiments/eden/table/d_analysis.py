"""003-D natural room use, fixed-time visual interventions and paired contrasts."""
import argparse
from d_life import OUT, token, readnp, np, ARMS, GROUPS, csvout, run_jobs, BASE, CFG

MODES = ('shared', 'private', 'closed')


def sequences(first, second):
    """Counts per pair. Simultaneous wins break the chain; empty ticks do not."""
    both = first & second
    actor = np.where(both, 2, second.astype('i1'))
    same = np.zeros(len(first), int)
    alternate = np.zeros(len(first), int)
    for i, mask in enumerate(first | second):
        turns = actor[i, mask]
        valid = (turns[:-1] != 2) & (turns[1:] != 2)
        switched = turns[:-1] != turns[1:]
        alternate[i] = (valid & switched).sum()
        same[i] = (valid & ~switched).sum()
    return same, alternate, both.sum(1)


def measure(z, mode, day=144):
    """Return metric -> (numerator, denominator), each an array over birth pairs."""
    a = np.flatnonzero(z['a'])
    b = z['mate'][a]
    n, steps = z['pos'].shape
    np.testing.assert_array_equal(np.sort(np.r_[a,b]), np.arange(n))
    assert steps % day == 0
    days = steps//day
    ones = np.ones(len(a), int)
    indoor = z['pos'] >= BASE
    after = np.column_stack([indoor[:, 1:], z['final_pos'] >= BASE])
    np.testing.assert_array_equal(z['enter'], ~indoor & after)
    np.testing.assert_array_equal(z['slot'] >= 0, indoor)
    back = indoor & ~after
    near, free, seen = z['near'], z['free'], z['seen']
    won, intent, hidden = z['won'], z['intent'], z['hidden']
    np.testing.assert_array_equal(intent >= 0, indoor & free)
    active = intent >= 0
    reachable = active & near
    available = reachable & (z['remaining'] == 0)
    blocked = reachable & ~available
    attempt = intent == 4
    assert not ((attempt & ~available) | (won & ~attempt)).any()
    assert not (seen & ~indoor).any()
    assert not (z['release_other'] & (z['remaining'] != 0)).any()
    np.testing.assert_array_equal(intent, z['device'])
    if mode == 'closed':
        assert not (indoor | after).any()
    if mode != 'shared':
        assert not z['release_other'].any()
        np.testing.assert_array_equal(won, attempt)
    else:
        np.testing.assert_array_equal(won[a] | won[b], attempt[a] | attempt[b])
        assert not (won[a] & won[b]).any()

    def paired(x):
        return x[a]+x[b]

    def count(mask):
        return paired(mask.sum(1))

    person_days = 2*days*ones
    pair_days = days*ones
    metrics = {}
    for key, mask in (
        ('turns', won), ('attempts', attempt), ('entries', z['enter']), ('returns', back),
        ('indoor_ticks', indoor), ('indoor_free', active), ('reachable', reachable),
        ('available', available), ('available_unused', available & ~attempt),
        ('blocked', blocked), ('blocked_idle', blocked & (intent == 5)),
        ('free_ticks', free), ('sleep_ticks', z['act'] == 13),
        ('food_ticks', np.isin(z['act'], [11, 12, 14, 15])),
    ):
        metrics[key+'_per_person_day'] = count(mask), person_days
    metrics['minutes_inside_per_person_day'] = 10*count(indoor), person_days
    for key, mask in (('entered', z['enter']), ('near', near), ('reachable', reachable),
                      ('available', available), ('attempted', attempt), ('turned', won)):
        metrics[key+'_people'] = paired(mask.any(1).astype(int)), 2*ones
    metrics['min_energy'] = paired(z['energy'].min(1).astype(float)), 2*ones
    metrics['survival'] = paired(z['alive'].astype(int)), 2*ones
    can_exit = active & (z['slot'] == 1)
    metrics['exit_when_possible'] = count(back & can_exit), count(can_exit)
    metrics['attempt_when_available'] = count(attempt), count(available)
    metrics['idle_when_blocked'] = count(blocked & (intent == 5)), count(blocked)
    metrics['won_when_attempted'] = count(won), count(attempt)
    mutual = seen[a] & seen[b]
    for key, mask in (('together', indoor[a] & indoor[b]), ('mutual', mutual),
                      ('mutual_free', mutual & active[a] & active[b])):
        dates = mask.reshape(len(a), days, day).any(2).sum(1)
        metrics[key+'_days'] = dates, ones
        metrics[key+'_ticks_per_pair_day'] = mask.sum(1), pair_days
        metrics[key+'_pairs'] = (dates > 0).astype(int), ones
        metrics[key+'_repeat_pairs'] = (dates >= 2).astype(int), ones
    same, switched, simultaneous = sequences(won[a], won[b])
    metrics['alternation'] = switched, switched+same
    metrics['same_actor'] = same, switched+same
    metrics['simultaneous_turns_per_pair_day'] = simultaneous, pair_days
    contest = attempt[a] & attempt[b]
    metrics['simultaneous_attempts_per_pair_day'] = contest.sum(1), pair_days
    metrics['simultaneous_attempt_pairs'] = contest.any(1).astype(int), ones

    metrics['both_turned_pairs'] = (won[a].any(1) & won[b].any(1)).astype(int), ones

    if mode == 'shared':
        metrics['first_wins_contest'] = (won[a] & contest).sum(1), contest.sum(1)
        release = z['release_other']
        delay = CFG['cooldown']+1
        assert not release[:, :delay].any()
        np.testing.assert_array_equal(release[:, delay:], won[z['mate'], :-delay])
        eligible = release & available & seen
        for key, mask in (
            ('inside', indoor), ('near', indoor & near), ('free', reachable),
            ('eligible', eligible), ('absent', ~indoor), ('too_far', indoor & ~near),
            ('busy', indoor & near & ~free), ('unseen', reachable & ~seen),
        ):
            metrics['release_'+key] = count(release & mask), count(release)
        p_diff = z['p_turn'].astype(float) - z['p_hidden']
        flip = attempt != (hidden == 4)
        for key, value in (
            ('attempt_changed', flip), ('action_changed', intent != hidden),
            ('attempt_live', attempt), ('attempt_hidden', hidden == 4),
            ('only_live', attempt & (hidden != 4)), ('only_hidden', ~attempt & (hidden == 4)),
            ('won', won), ('prob_diff', p_diff), ('prob_abs_diff', np.abs(p_diff)),
            ('device_changed', intent != z['device']),
        ):
            metrics['release_'+key] = count(np.where(eligible, value, 0)), count(eligible)
        for key, mask in [('eligible', eligible), ('changed', eligible & flip)]:
            metrics['release_'+key+'_people'] = paired(mask.any(1).astype(int)), ones*2
            metrics['release_'+key+'_pairs'] = (count(mask) > 0).astype(int), ones
        unlocked = blocked & (z['if_open'] == 4)
        metrics['unlock_extra_attempts'] = count(unlocked), count(blocked)
        metrics['unlock_extra_per_person_day'] = count(unlocked), person_days
        metrics['unlock_idle_to_attempt'] = count(unlocked & (intent == 5)), count(blocked & (intent == 5))
    return metrics


def collect(job):
    seed, arm = job
    values = {}
    ids = None
    for mode in MODES:
        z = readnp(OUT/'raw'/mode/token(seed, arm))
        a = np.flatnonzero(z['a'])
        b = z['mate'][a]
        pairs = np.column_stack([z['ids'][a], z['ids'][b]])
        order = pairs[:, 0].argsort()
        if ids is None:
            ids = pairs[order]
        np.testing.assert_array_equal(ids, pairs[order])
        assert z['pos'].shape[1] == CFG['days']*144
        for metric, (num, den) in measure(z, mode).items():
            values[mode, metric] = np.column_stack([num, den])[order]
        del z
    return ids, list(values), np.stack(list(values.values()), axis=1)


def summary(group, blocks, keys, draws=CFG['bootstrap']):
    """Resample birth pairs once for all modes, preserving ratio denominators."""
    cols = {k:i for i, k in enumerate(keys)}
    rng = np.random.default_rng(CFG['seed'])
    joint = np.zeros((draws+1, len(keys)*2))
    for block in blocks:
        data = block.reshape(len(block), -1)
        n = len(data)
        joint[0] += data.sum(0)
        for j in range(1, draws+1, 500):
            target = joint[j:j+500]
            freq = rng.multinomial(n, np.full(n, 1/n), size=len(target))
            target += freq @ data
    counts = joint.reshape(draws+1, len(keys), 2)
    means = np.full(counts.shape[:2], np.nan)
    np.divide(counts[...,0], counts[...,1], where=counts[...,1]>0, out=means)
    for (mode, metric), i in cols.items():
        refs = [None]
        if mode == 'shared':
            refs.extend(m for m in ('private', 'closed') if (m, metric) in cols)
        for ref in refs:
            name = mode if ref is None else mode+'-'+ref
            rate = means[:,i].copy()
            ref_total, ref_n = '', ''
            if ref is not None:
                k = cols[ref, metric]
                rate -= means[:,k]
                ref_total, ref_n = counts[0,k]
            boot = rate[1:][np.isfinite(rate[1:])]
            lo, hi = np.percentile(boot, [2.5,97.5]) if len(boot) else ('','')
            yield dict(group=group, mode=name, metric=metric, pairs=sum(map(len, blocks)),
                       total=counts[0,i,0], n=counts[0,i,1], ref_total=ref_total, ref_n=ref_n,
                       mean=rate[0] if np.isfinite(rate[0]) else '', lower=lo, upper=hi,
                       valid_draws=len(boot))


def main(stage):
    jobs = [(seed, arm) for seed in GROUPS[stage] for arm in ARMS]
    data = run_jobs(collect, jobs)
    keys = data[0][1]
    names = [f'{mode}_{metric}_{stat}' for mode, metric in keys for stat in ('sum','n')]
    ids, blocks = {}, {}
    for (seed, arm), (pairs, labels, values) in zip(jobs, data):
        np.testing.assert_array_equal(ids.setdefault(seed, pairs), pairs)
        assert labels == keys
        blocks.setdefault(seed, np.zeros_like(values))[:] += values
    csvout(OUT/f'd-pairs-{stage}.csv',
           (dict(seed=seed, arm=arm, a=a, b=b, **dict(zip(names, values[i].ravel())))
            for (seed, arm), (pairs, labels, values) in zip(jobs, data)
            for i, (a,b) in enumerate(pairs)))
    groups = GROUPS if stage == 'all' else {stage: GROUPS[stage]}
    csvout(OUT/f'd-summary-{stage}.csv', (row for group, seeds in groups.items()
           for row in summary(group, [blocks[s] for s in seeds], keys)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    main(parser.parse_args().stage)
