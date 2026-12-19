"""002-I. Check the body tapes and independently reconstruct personal pages.

Run python -B audit.py after life.py and study.py. Daily minutes are per path
per day. Energy and radius extrema include all paths in the stated period.
"""
from runpy import run_path

from life import BODY, DAY, NEW, OUT, RAW, SEEDS, WIDTHS, initial, np, tiny_load, w
from journal import CFG, PAGE, START
from numba import njit

BLOCK = CFG['period']*DAY
T = CFG['days']*DAY
HALF = DAY//2
equal = np.testing.assert_array_equal
# Apply F's separate accounting and reachability checks to each widened yard.
checks = run_path(str(w.f.HERE/'audit.py'))
account = w.bind(checks['body'], LENGTH=BLOCK)
choices = checks['choices']
G = w.grid(max(WIDTHS.values()))
RADIUS = np.maximum(abs(G.X), abs(G.Y))
SITE = np.full(len(G.X), -1, 'i1')
for j, (x, y) in enumerate(w.f.CFG['centers']):
    near = abs(G.X-x)+abs(G.Y-y) <= 3
    assert (SITE[near] == -1).all()
    SITE[near] = j
RAIN = np.array([w.habitat.weather_at(t-w.f.BASE) == 1 for t in range(START, START+T)])


@njit
def garden(estate, note, obs, rain):
    """Rebuild flowers and supply from day 282, including changes out of sight."""
    beds = estate[:, :, 0].copy()
    water = estate[:, :, 1].copy() % 10
    for i in range(len(beds)):
        for t in range(len(rain)):
            if t % 12 == 0 and rain[t]:
                for j in range(4):
                    beds[i,j] = beds[i,j] % 10 + 10
                    water[i,j] = min(4, water[i,j]+1)
            if t % HALF == 0:
                for j in range(4):
                    x = beds[i,j]
                    beds[i,j] = (x % 10 + int(x % 10 >= 4 or 11 <= x <= 13)) % 6
            j = obs[i,t,0]
            if j < 0:
                continue
            assert obs[i,t,1] == beds[i,j] and obs[i,t,3] == water[i,j]
            k = note[i,t,3]
            phase = beds[i,j] % 10
            if k == 0:
                if phase == 0 or phase == 5:
                    beds[i,j] += 1-phase
                else:
                    beds[i,j] = phase+10
            if k == 1 and water[i,j] > 0:
                water[i,j] -= 1
                beds[i,j] = phase+10
            assert obs[i,t,2] == beds[i,j]
    return beds, water


def physical(seed, arm, token, tape):
    p = initial(seed, arm)
    n = len(p.ids)
    assert len(np.unique(p.ids)) == n
    for name in ('ids', 'layout', 'asleep'):
        equal(tape[name], getattr(p, name))
    equal(tape['start'], p.y.pos)
    z, note, obs = (tape[k] for k in ('trace', 'note', 'obs'))
    assert z.shape == (n,T,16) and note.shape == (n,T,5) and obs.shape == (n,T,4)
    for b, (day, width) in enumerate(WIDTHS.items()):
        sl = slice(b*BLOCK, (b+1)*BLOCK)
        p.expand(width)
        q = tiny_load(BODY/f'end{day+CFG["period"]}-{token}')
        assert (q.tick, q.width, q.seed, q.arm) == (p.tick+BLOCK, width, seed, arm)
        assert q.alive.all() and q.burn == .5
        equal(q.ids, p.ids)
        equal(q.layout, p.layout)
        equal(q.y.at, q.startAt+600*q.tick)
        act, prev = account(p, q, z[:,sl])
        r, t = choices(p, z[:,sl], note[:,sl], act, prev)
        visible = np.where(act == 13, -1, SITE[prev])
        eye = obs[:,sl]
        equal(eye[...,0], visible)
        assert (eye[visible < 0] == -1).all()
        equal(visible[r,t], note[:,sl][r,t,0])
        beds, water = garden(p.estate, note[:,sl], eye, RAIN[sl])
        equal(beds, q.estate[:,:,0])
        equal(water, q.estate[:,:,1] % 10)
        p = q


def history(eye, hand, starts):
    """Work backwards from each site's first view in consecutive half-days.

    Sorted sight times allow a separate lookup of the last sight before the
    latest sleep. A hand at the target tick occurs *after* the forecast.
    """
    site, before, after, supply = eye.T
    old = before % 10 + 6*(before >= 10)
    new = after % 10 + 6*(after >= 10)
    touch = np.flatnonzero(hand >= 0)
    kind = hand[touch]
    event = kind + (kind >= 2) + ((kind == 1) & (supply[touch] == 0))
    rows = [np.column_stack((touch, touch, site[touch], old[touch], event,
                             new[touch], np.zeros(len(touch), int)))]
    for j in range(4):
        seen = np.flatnonzero(site == j)
        i = np.flatnonzero(np.diff(seen//HALF) == 1)
        prev, end = seen[i], seen[i+1]
        # Sentinel -1 means no prior sleep, view, or hand in the study.
        sleep = np.r_[-1, starts][np.searchsorted(starts, end)]
        pin = np.r_[-1, seen][np.searchsorted(seen, sleep)]
        actions = touch[site[touch] == j]
        last = np.r_[-1, actions][np.searchsorted(actions, end)]
        flag = np.where(pin//HALF != prev//HALF, 3, np.where(last > pin, 2, 1))
        origin = np.where(flag == 1, pin, prev)
        assert (last <= origin).all()
        # A daytime nap after 08:00 could replace the preceding night's pin.
        # Verify the order for every morning question, not only those at 08:00.
        morning = (flag == 1) & (end % DAY < HALF)
        assert (origin[morning] < sleep[morning]).all()
        assert (sleep[morning] < end[morning]//DAY*DAY).all()
        rows.append(np.column_stack((origin, end, site[end], new[origin],
                                     5+RAIN[end], old[end], flag)))
    data = np.concatenate(rows)
    # At a shared tick, read the garden first and then record the hand.
    return data[np.lexsort((data[:,6] == 0, data[:,1]))].T


def personal(eye, hand, starts, pages, flags, refs, onset, draws):
    origin, end, site, old, event, new, flag = history(eye, hand, starts)
    for field, expected in zip(PAGE.names, (origin+START, end+START, site, old, event,
                                            new, np.searchsorted(starts, end)), strict=True):
        equal(pages[field], expected)
    equal(flags, flag)
    key = old*7+event
    order = np.argsort(key, kind='stable')
    prev = np.full(len(order), -1)
    prev[order[1:]] = np.where(np.diff(key[order]) == 0, order[:-1], -1)
    equal(refs, prev)
    size = np.searchsorted(end, starts)
    equal(onset, np.column_stack((START+starts, size)))
    assert draws.shape == (len(size), 4, CFG['replays'])
    assert (draws[size == 0] == -1).all()
    valid = size > 0
    picked = draws[valid]
    assert (picked >= 0).all() and (picked < size[valid,None,None]).all()
    assert (end[picked] < starts[valid,None,None]).all()
    assert (picked[:,3] >= size[valid,None]-CFG['keep']).all()
    previous = np.r_[0, size[:-1]][valid]
    assert (picked[:,0] >= np.where(previous < size[valid], previous, 0)[:,None]).all()


def audit(seed, arm):
    token = w.key(seed, arm)
    with np.load(RAW/f'run-{token}') as f:
        tape = dict(f)
    physical(seed, arm, token, tape)
    ids = tape['ids']
    act = tape['trace'][...,5].astype('i1')
    nap = act == 13
    starts = nap & ~np.column_stack((tape['asleep'], nap[:,:-1]))
    hands = tape['note'][...,3]
    with np.load(OUT/'course'/f'run-{token}') as f:
        equal(f['ids'], ids)
        pages, flags, refs, onset, draws, offsets, sleeps = (
            f[k] for k in ('pages','flags','refs','onset','draws','offsets','sleeps'))
    assert pages.dtype == PAGE and len(pages) == len(refs) == len(flags)
    assert len(onset) == len(draws)
    assert len(offsets) == len(ids)+1 and offsets[0] == 0 and offsets[-1] == len(pages)
    assert (np.diff(offsets) >= 0).all()
    equal(sleeps, np.r_[0, starts.sum(1).cumsum()])
    assert sleeps[-1] == len(onset)
    for i in range(len(ids)):
        a = slice(*offsets[i:i+2])
        b = slice(*sleeps[i:i+2])
        personal(tape['obs'][i], hands[i], np.flatnonzero(starts[i]), pages[a],
                 flags[a], refs[a], onset[b], draws[b])
    check = dict(seed=seed, arm=arm, paths=len(ids), ticks=act.size,
                 visible=(tape['obs'][...,0] >= 0).sum(), touches=(hands >= 0).sum(),
                 pages=len(pages), pinned=(flags == 1).sum(), intervened=(flags == 2).sum(),
                 ordinary=(flags == 3).sum(), onsets=len(onset), selections=(draws >= 0).sum())
    rows = []
    for lo, hi in [(0,T)] + [(j,j+BLOCK) for j in range(0,T,BLOCK)]:
        sl = slice(lo,hi)
        a = act[:,sl]
        z = tape['trace'][:,sl]
        start = tape['start'] if not lo else tape['trace'][:,lo-1,0]
        radius = RADIUS[np.column_stack((start, z[...,0])).astype(int)]
        rows.append(dict(seed=seed, first=(START+lo)//DAY+1, last=(START+hi)//DAY,
                         paths=len(ids), survived=int(z[:,-1,15].sum()),
                         meals=((a == 11) | (a == 12)).sum(), travel=(a >= 14).sum(),
                         free=(a <= 10).sum(), hobby=(hands[:,sl] >= 0).sum(),
                         sleep=(a == 13).sum(), onsets=starts[:,sl].sum(),
                         min_energy=z[...,6].min(), max_radius=radius.max(),
                         radius_sum=radius.max(1).sum()))
    return ids, check, rows


def summarize(rows):
    main = w.CFG['main']
    old = [s for s in SEEDS if s != CFG['exclude_example']]
    groups = dict(main=main, replication=[s for s in old if s not in main], all=old+[NEW])
    groups.update({str(s):[s] for s in SEEDS+[NEW]})
    for group, seeds in groups.items():
        for first, last in sorted({(r['first'],r['last']) for r in rows}):
            batch = [r for r in rows if r['seed'] in seeds and (r['first'],r['last']) == (first,last)]
            def total(k):
                return sum(r[k] for r in batch)
            days = total('paths')*(last-first+1)
            assert 144*days == sum(total(k) for k in ('meals','travel','free','sleep'))
            yield dict(group=group, first=first, last=last, paths=total('paths'),
                       survived=total('survived'), meals=total('meals')/days,
                       food_min=10*(total('meals')+total('travel'))/days,
                       travel_min=10*total('travel')/days, free_min=10*total('free')/days,
                       hobby_min=10*total('hobby')/days, sleep_min=10*total('sleep')/days,
                       onsets=total('onsets'), onsets_per_day=total('onsets')/days,
                       min_energy=min(r['min_energy'] for r in batch),
                       max_radius=max(r['max_radius'] for r in batch),
                       mean_max_radius=total('radius_sum')/total('paths'))


if __name__ == '__main__':
    reports, rows = [], []
    for seed in SEEDS+[NEW]:
        people = None
        for arm in w.CFG['arms']:
            ids, report, stats = audit(seed, arm)
            if people is not None:
                equal(ids, people)
            people = ids
            reports.append(report)
            rows.extend(stats)
            print(seed, arm, report['paths'], report['pages'], flush=True)
    daily = list(summarize(rows))
    assert {r['paths'] for r in daily if r['group'] == 'all'} == {5088}
    w.write_csv(OUT/'daily.csv', daily)
    w.write_csv(OUT/'verification.csv', reports)
