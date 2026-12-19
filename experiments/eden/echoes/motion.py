"""002-H paired behavior, anchored on first input, including zero contrasts."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from echo import OUT, RAW, CFG, SEEDS, DAY, w, np

G = w.grid(max(CFG['widths']))
RADIUS = np.maximum(abs(G.X), abs(G.Y))
SITE = np.full(len(G.X), -1, 'i1')
for j, (x, y) in enumerate(w.f.CFG['centers']):
    SITE[abs(G.X-x) + abs(G.Y-y) <= 3] = j

LIFE = ('alive', 'lowest_energy', 'meal_steps', 'travel_steps', 'sleep_steps',
        'free_steps', 'touches', 'max_radius')
SHORT = ('idle_6', 'move_6', 'touch_6', 'same_touch_6', 'exit_6')
WINDOW = SHORT + ('return_24h',)
EVENTS = ('route', 'changed')


def first(mask):
    return int(mask.argmax()) if mask.any() else None


def lifetime(z, note, start):
    pos = np.r_[start, z[:, 0].astype(int)]
    far = pos[RADIUS[pos].argmax()]
    a = z[:, 5]
    return dict(alive=int(z[-1, 15]), lowest_energy=z[:, 6].min(),
                meal_steps=((a == 11) | (a == 12)).sum(),
                travel_steps=((a == 14) | (a == 15)).sum(),
                sleep_steps=(a == 13).sum(), free_steps=(a <= 10).sum(),
                touches=(note[:, 3] >= 0).sum(), max_radius=RADIUS[far],
                far_x=G.X[far], far_y=G.Y[far])


def window(z, note, t, site, kind):
    # Positions are recorded after acting. The pre-action position is inside.
    inside = SITE[z[t:t+DAY, 0].astype(int)] == site
    a = z[t:t+6, 5]
    hand = note[t:t+6, 3]
    same = (hand == kind) & (note[t:t+6, 0] == site)
    return dict(idle_6=((a == 10) & (hand < 0)).sum(),
                move_6=(a < 4).sum(), touch_6=(hand >= 0).sum(),
                same_touch_6=same.sum(), exit_6=int(not inside[:6].all()),
                return_24h=int((~inside[:-1] & inside[1:]).any()))


def path(seed, arm, identity, start, trace, mute, note, quiet, route, changed):
    diff = ((trace[:, 5] != mute[:, 5]) | (trace[:, 0] != mute[:, 0])
            | (note[:, 3] != quiet[:, 3]))
    t0 = first(diff)
    row = dict(seed=seed, arm=arm, id=identity, diverged=int(t0 is not None),
               first_diff=t0, diff_steps=diff.sum(), inputs=(route >= 0).sum(),
               changed_inputs=changed.sum())
    assert (route[changed] >= 0).all()
    branches = [('echo', trace, note), ('mute', mute, quiet)]
    for label, z, log in branches:
        row.update({label+'_'+k:v for k,v in lifetime(z, log, start).items()})
    for event, mask in zip(EVENTS, (route >= 0, changed)):
        t = first(mask)
        assert t0 is None or (t is not None and t <= t0)
        prefix = event+'_'
        row[prefix+'step'] = t
        site, kind = divmod(int(route[t]), 4) if t is not None else (None, None)
        row[prefix+'site'] = site
        row[prefix+'kind'] = kind
        remaining = 0 if t is None else len(route)-t
        row[prefix+'diff_now'] = int(diff[t]) if remaining else None
        row[prefix+'diff_6'] = int(diff[t:t+6].any()) if remaining >= 6 else None
        for label, z, log in branches:
            values = {}
            if remaining:
                assert SITE[int(z[t-1, 0]) if t else start] == site
                assert log[t, 0] == site and kind in log[t, 1:3]
                values = window(z, log, t, site, kind)
            for k in WINDOW:
                needed = DAY if k == 'return_24h' else 6
                row[prefix+label+'_'+k] = values[k] if remaining >= needed else None
    return row


def paths(seed, arm):
    with np.load(RAW/f'run-{w.key(seed, arm)}') as src:
        keys = ('ids','start','trace','mute','note','quiet','route','changed')
        for args in zip(*(src[k] for k in keys), strict=True):
            yield path(seed, arm, *args)


def measures():
    for k in LIFE:
        yield 'life', k, 'echo_'+k, 'mute_'+k
    for k in ('diverged', 'diff_steps', 'inputs', 'changed_inputs'):
        yield 'life', k, k, None
    for event in EVENTS:
        for k in WINDOW:
            yield event, k, event+'_echo_'+k, event+'_mute_'+k
        for k in ('diff_now', 'diff_6'):
            yield event, k, event+'_'+k, None


def summarize(group, rows):
    clusters, ix = np.unique([(r['seed'], r['id']) for r in rows], axis=0, return_inverse=True)
    ix = ix.ravel()
    n = len(clusters)
    metrics = list(measures())
    totals = []
    stats = []
    for event, metric, left, right in metrics:
        x = np.array([r[left] for r in rows], float)
        valid = np.isfinite(x)
        y = np.array([r[right] for r in rows], float) if right else np.zeros_like(x)
        delta = (x-y)[valid]
        count = np.bincount(ix[valid], minlength=n)
        totals.extend((count, np.bincount(ix[valid], weights=delta, minlength=n)))
        eligible = len(rows) if event == 'life' else sum(r[event+'_step'] is not None for r in rows)
        stats.append(dict(group=group, event=event, metric=metric, paths=len(rows),
                          eligible=eligible, complete=len(delta), clusters=np.count_nonzero(count),
                          echo=x[valid].mean() if right and len(delta) else None,
                          mute=y[valid].mean() if right and len(delta) else None,
                          estimate=delta.mean() if len(delta) else None,
                          negative=(delta < 0).sum(), zero=(delta == 0).sum(), positive=(delta > 0).sum()))
    # Each draw reweights all childhood paths of one birth together.
    rng = np.random.default_rng(CFG['random'])
    matrix = np.stack(totals, axis=1)
    boot = np.empty((CFG['resamples'], matrix.shape[1]))
    for i in range(0, len(boot), 256):
        chunk = boot[i:i+256]
        chunk[:] = rng.multinomial(n, np.full(n, 1/n), len(chunk)) @ matrix
    for j, row in enumerate(stats):
        denom, num = boot[:, 2*j:2*j+2].T
        keep = denom > 0
        ci = np.percentile(num[keep]/denom[keep], [2.5, 97.5]) if row['clusters'] > 1 else (None, None)
        yield dict(row, low=ci[0], high=ci[1])


def main():
    seeds = [s for s in SEEDS if s != w.CFG['example']]
    groups = {'main':w.CFG['main'], **{str(s):[s] for s in SEEDS if s not in w.CFG['main']},
              'all':seeds}
    rows = [r for s in SEEDS for a in w.CFG['arms'] for r in paths(s, a)]
    stats = [r for group, batch in groups.items()
             for r in summarize(group, [p for p in rows if p['seed'] in batch])]
    w.write_csv(OUT/'motion_paths.csv', rows)
    w.write_csv(OUT/'motion.csv', stats)


if __name__ == '__main__':
    main()
