"""Same-start three-slot experiments, using the exact conditional movement kernel."""
from motion import (np, G, SITE, KEY, ARMS, GROUPS, OUT, SPLIT, CFG, A, token, readnp,
                    choose, probability, view_key, save, run_jobs, csvout, DAY)
from numba import njit
import sys

@njit
def read_before(h, key, old, act, counts, index):
    # Capture all nine input-dependent distributions PRIOR to counting the action.
    j = 0
    for r in range(len(old)):
        for t in range(old.shape[1]):
            if old[r, t] < 0:
                continue
            counts[j] = h[r]
            index[r, t] = j
            k = key[r, t]
            if k < 9:
                h[r, k, act[r, t]] += 1
            j += 1


def tables(z):
    old = z['raw_dir']
    move = old >= 0
    h = z['h0'].copy()
    idx = np.full(old.shape, -1, 'i4')
    counts = np.empty((move.sum(), 9, 4), 'i4')
    key = view_key(z['view'])
    read_before(h, key, old, z['act'], counts, idx)
    np.testing.assert_array_equal(h, z['h'])
    prob = np.full((len(counts), 10, 4), .25)
    prob[:, :9] = probability(counts)
    r, t = np.nonzero(move)
    p = prob[idx[r,t], key[r,t]]
    np.testing.assert_array_equal(p.astype('f4'), z['probs'][move])
    np.testing.assert_array_equal(choose(p, z['unif'][move]), z['act'][move])
    # For a non-mover, all substituted target views have the same chosen action.
    def response(person, step, view):
        j = idx[person, step]
        variable = j >= 0
        p = np.full((len(j), 4), .25)
        p[variable] = prob[j[variable], view[variable]]
        a = np.where(variable, choose(p, z['unif'][person, step]), z['act'][person, step])
        return a, p
    return key, response


def alternate(here, old):
    options = (old[:,None]+np.arange(1,4))%4
    legal = SITE[G.D[here[:,None], options]] >= 0
    assert legal.any(1).all()
    return options[np.arange(len(old)), legal.argmax(1)]


def follower(pos, cue):
    # Follow the horizontal projection first, then depth. Stay if aligned.
    sx = 2-KEY[pos]%3
    sz = KEY[pos]//3
    dx, dz = cue%3-sx, cue//3-sz
    direction = np.select([dx<0, dx>0, dz<0, dz>0], [0, 1, 2, 3], default=10)
    to = np.where(direction == 10, pos, G.D[pos, direction.clip(0, 3)])
    return direction, to


def actual(z):
    pos, act, free, mate = z['pos'], z['act'], z['free'], z['mate']
    key, react = tables(z)
    mutual = (key < 9) & (key[mate] < 9)
    eligible = mutual & free & free[mate] & (z['raw_dir'] >= 0)
    eligible[:, :SPLIT] = False
    eligible[:, -2:] = False
    eligible[:, :-1] &= SITE[pos[:, 1:]] >= 0
    r, t = np.nonzero(eligible)
    q, one, two = mate[r], t+1, t+2
    initial = act[r, t]
    here = pos[r, t]
    alt = alternate(here, initial)
    np.testing.assert_array_equal(G.D[here, initial], pos[r,one])
    # The partner can move freely in t and may have left or gone to sleep by t+1.
    orig_x = KEY[pos[r, one]]
    alt_x = KEY[G.D[here, alt]]
    assert ((orig_x < 9) & (alt_x < 9) & (orig_x != alt_x)).all()
    receives = key[q, one] < 9
    np.testing.assert_array_equal(key[q, one], np.where(receives, orig_x, 9))
    b0, p0 = react(q, one, key[q,one])
    b1, p1 = react(q, one, np.where(receives, alt_x, 9))
    np.testing.assert_array_equal(b0, act[q,one])
    changed = b0 != b1
    assert (receives[changed] & (b0[changed]<4) & (b1[changed]<4)).all()
    # Only a change within the movement kernel can alter the partner's position.
    reference = pos[q, two]
    new_pos = reference.copy()
    new_pos[changed] = G.D[pos[q[changed],one[changed]], b1[changed]]
    viewer = (SITE[pos[r, two]] >= 0) & (act[r,two] != 13)
    # A cannot have crossed to the other orchard in two ticks.
    assert (SITE[pos[r[viewer], two[viewer]]] == SITE[here[viewer]]).all()
    y0 = key[r, two]
    y1 = np.where(viewer & changed, KEY[new_pos], y0)
    a0, pa = react(r, two, y0)
    a1, pb = react(r, two, y1)
    np.testing.assert_array_equal(a0, act[r,two])
    assert not ((a0 != a1) & ~changed).any()
    visible = (y0 < 9) & (y1 < 9)
    strict = visible & (a0 != a1)
    # Cuts are evaluated on precisely the same visual start. No t+1 signal ->
    # no altered response. No t+2 signal -> compare the same masked key twice.
    no_out, _ = react(q, one, np.full(len(r),9))
    no_back, _ = react(r, two, np.full(len(r),9))
    movie_b, _ = react(q, one, key[q,one])
    movie_a, _ = react(r, two, y0)
    # An externally supplied follower has its own control law, independent of B.
    device = []
    for cue in (orig_x, alt_x):
        d, dest = follower(pos[q,one], cue)
        returned, _ = react(r, two, np.where(viewer & receives, KEY[dest], y0))
        device.append((np.where(receives, d, b0), returned))
    follower_loop = (device[0][0]!=device[1][0]) & (device[0][1]!=device[1][1])
    return dict(row=r, partner=q, time=t, initial=initial, alternative=alt, receives=receives,
                b0=b0, b1=b1, y0=y0, y1=y1, a0=a0, a1=a1, changed=changed, returned=visible & changed,
                strict=strict, broad=a0!=a1, follower=follower_loop,
                tv_b=np.abs(p0-p1).sum(1)*.5, tv_a=np.abs(pa-pb).sum(1)*.5,
                no_out=no_out, no_back=no_back, movie_b=movie_b, movie_a=movie_a)


def paired(a, b, v):
    return v[a]+v[b]


def process(job):
    seed, arm = job
    name = token(seed, arm)
    z = readnp(OUT/'raw'/'live'/name)
    x = actual(z)
    save(OUT/'probes'/name, **x)
    r, n = x['row'], len(z['ids'])
    a = np.flatnonzero(z['a'])
    b = z['mate'][a]
    per = {}
    for k in ('receives','changed','returned','strict','broad','follower','tv_b','tv_a'):
        per[k] = np.bincount(r, weights=x[k].astype(float), minlength=n)
    per['starts'] = np.bincount(r, minlength=n)
    # Kernel-derived negative controls, varying the unseen direction while both
    # masked observations are held fixed. The forced first step is never scored.
    assert (x['movie_b'] == x['b0']).all() and (x['movie_a'] == x['a0']).all()
    old = readnp(A/'raw'/name)
    np.testing.assert_array_equal(z['ids'], old['ids'])
    before = (old['view'][:, :, 2] >= 0).any(1)
    common = dict(ever_a=before[a] | before[b], has_loop=paired(a,b,per['strict'])>0,
                  has_start=paired(a,b,per['starts'])>0)
    for k,v in per.items():
        common[k] = paired(a,b,v)
    for mode in CFG['conditions']:
        y = z if mode == 'live' else readnp(OUT/'raw'/mode/name)
        np.testing.assert_array_equal(y['ids'], z['ids'])
        seen = y['view'][..., 2] >= 0
        moved = y['raw_dir'] >= 0
        diff = moved & (y['act'] != y['raw_dir'])
        assert not (diff & ~seen).any()
        if mode == 'fixed':
            assert not diff.any()
        # Describe aligned activity irrespective of sight, not as evidence of influence.
        sync = (y['act'][a] == y['act'][b]) & (y['act'][a] < 4)
        opportunity = y['free'][a] & y['free'][b]
        sleep = (y['act']==13)
        for key, arr in dict(seen=seen, input_moves=moved & seen, changed=diff, sleep=sleep,
                             leisure=y['free']).items():
            common[mode+'_'+key] = paired(a,b,arr.sum(1))
        common[mode+'_sync'] = sync.sum(1)
        common[mode+'_both_free'] = opportunity.sum(1)
        common[mode+'_both_seen'] = (seen[a] & seen[b]).sum(1)
    assert (common['starts'] >= common['strict']).all()
    rows = [dict(seed=seed,arm=arm,a=z['ids'][ra],b=z['ids'][rb], **{
        k:float(v[i]) if k.startswith('tv_') else int(v[i]) for k,v in common.items()})
        for i,(ra,rb) in enumerate(zip(a,b))]
    directions = [dict(seed=seed,arm=arm,who=z['ids'][u],partner=z['ids'][z['mate'][u]],
        **{k:v[u] for k,v in per.items()}) for u in range(n)]
    return rows, directions


def ratio_table(rows, groups, rates):
    # Keep complete birth pairs together, also when the denominator is zero.
    totals = {}
    columns = list(dict.fromkeys(v for ratio in rates.values() for v in ratio))
    for d in rows:
        agg = totals.setdefault(d['seed'], {})
        v = agg.setdefault(d['a'], np.zeros(len(columns)))
        v += np.array([d[k] if k != 'histories' else 1 for k in columns])
    for group, seeds in groups.items():
        rng = np.random.default_rng(303103)
        boot = np.zeros((CFG['bootstrap'],len(columns)))
        summed = np.zeros(len(columns))
        for s in seeds:
            values = np.array(list(totals[s].values()))
            summed += values.sum(0)
            n = len(values)
            for j in range(0, len(boot), 500):
                w = rng.multinomial(n,np.full(n,1/n),size=min(500,len(boot)-j))
                boot[j:j+len(w)] += w @ values
        for label, (num, den) in rates.items():
            i,j = columns.index(num),columns.index(den)
            valid = boot[:,j] > 0
            lo, hi = np.percentile(boot[valid,i]/boot[valid,j],[2.5,97.5]) if valid.any() else (None,None)
            yield dict(group=group,metric=label,numerator=summed[i],denominator=summed[j],
                       rate=summed[i]/summed[j] if summed[j] else None,
                       lower=lo,upper=hi,valid_draws=valid.sum())


def main(stage):
    groups = {'initial':GROUPS['initial']} if stage=='initial' else GROUPS
    results = run_jobs(process, [(s,a) for s in groups.get('all',GROUPS['initial']) for a in ARMS], 3)
    rows, directions = [[row for item in results for row in item[j]] for j in (0,1)]
    csvout(OUT/f'probes-{stage}.csv', rows)
    csvout(OUT/f'directions-{stage}.csv',directions)
    rates = {k:(k,'starts') for k in ('receives','changed','returned','strict','broad','follower','tv_b','tv_a')}
    rates.update({k:(k,'histories') for k in ('has_loop','has_start')})
    for mode in CFG['conditions']:
        rates[mode+'_redirect'] = (mode+'_changed',mode+'_input_moves')
        rates[mode+'_sync'] = (mode+'_sync',mode+'_both_free')
    summary = list(ratio_table(rows, groups, rates))
    csvout(OUT/f'effects-{stage}.csv', summary)
    for r in summary:
        if r['metric'] in ('strict','broad','follower','has_loop','has_start','changed'):
            print(r['group'],r['metric'],r['numerator'],r['denominator'],round(r['rate'],6),
                  round(r['lower'],6),round(r['upper'],6))


if __name__ == '__main__':
    assert sys.argv[1] in ('initial','all')
    main(sys.argv[1])
