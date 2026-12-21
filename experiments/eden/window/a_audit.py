"""Read-only cross-check of 003-A checkpoints and tables. Run python -B a_audit.py all."""
import argparse
import csv
from common import (np, f, G, DAY, CFG, GROUPS, EXAMPLE, ARMS, OUT, token,
                    readnp, digest, csvout, check_snapshot)

equal = np.testing.assert_array_equal


def table(name, keys):
    with (OUT/f'{name}.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(r[k] for k in keys.split()): r for r in rows}
    assert len(result) == len(rows)
    return result


def check(row, **values):
    for key, value in values.items():
        if float(row[key]) != float(value):
            raise ValueError((key, row[key], value, row))


def personal(z, eye, seen, act, sleep):
    begin, limit = int(z['begin']), CFG['pages']
    for i, mask in enumerate(seen):
        ticks = np.flatnonzero(mask)
        # Fixed partner throughout A. The newest old page is the last sighting
        # before this day's boundary, provided it remains among the last 96.
        old = np.searchsorted(ticks, ticks // DAY * DAY) - 1
        valid = (old >= 0) & (np.arange(len(ticks)) - old <= limit)
        recall = np.full(len(mask), -1)
        recall[ticks[valid]] = begin + ticks[old[valid]]
        equal(z['recall'][i], recall)
        after = np.zeros(len(mask), bool)
        nights = np.flatnonzero(sleep[i])
        read = np.flatnonzero(recall >= 0)
        before = np.searchsorted(nights, read)
        if len(read):
            fresh = before > np.r_[0, before[:-1]]
            hits = read[fresh]
            after[hits] = nights[before[fresh]-1] > recall[hits]-begin
        equal(z['after_sleep'][i], after)
        pending = mask[-1]
        equal(eye['pending']['tick'][i], begin+len(mask)-1 if pending else -1)
        finished = ticks[ticks < len(mask)-1]
        equal(eye['size'][i], min(len(finished), limit))
        equal(eye['head'][i], len(finished) % limit)
        pages = eye['pages'][i]
        slots = np.arange(len(finished))[-limit:] % limit
        t = finished[-limit:]
        equal(pages['tick'][slots], begin+t)
        equal(pages['act'][slots], act[i, t])
        for j, key in enumerate(('own_x','own_depth','appearance','relative_dx','relative_depth')):
            equal(pages[key][slots], z['view'][i, t, j])


def audit(seed, arm, life, pairs, daily, layouts):
    name = token(seed, arm)
    old, memory = f.load(seed, arm)
    final = f.tiny_load(OUT/'body'/name)
    for folder in ('body', 'minds', 'raw', 'eyes'):
        assert digest(OUT/folder/name) == life[folder+'_sha256']
    z, eye, flowers = [readnp(OUT/k/name) for k in ('raw','eyes','flowers')]
    with np.load(OUT/'minds'/name) as m:
        assert str(m['body_sha256']) == str(eye['body_hash']) == life['body_sha256']
        equal(m['ids'], old.ids)
        equal(m['nights']-memory['nights'], flowers['sleeps'])
    assert (final.seed, final.arm, final.tick) == (seed, arm, 380*DAY)
    assert old.tick == z['begin'] == 366*DAY and eye['tick'] == final.tick
    ids = old.ids
    for other in (final.ids, z['ids'], eye['ids'], flowers['ids']):
        equal(ids, other)
    for k in ('mate', 'side', 'marks'):
        equal(z[k], eye[k])
    for k in ('first', 'layout', 'tree'):
        equal(getattr(old, k), getattr(final, k))
    equal(old.first, z['first'])
    equal(old.layout, z['layout'])
    equal(old.y.pos, z['start'])
    equal(old.asleep, z['asleep'])
    trace = z['trace']
    equal(z['before_position'], np.column_stack([old.y.pos, trace[:, :-1, 0]]))
    equal(final.y.pos, trace[:, -1, 0])
    equal(final.y.energy, trace[:, -1, 6])
    assert final.alive.all() and np.isfinite(trace).all()
    code, hands = trace[..., 5], z['note'][..., 3]
    assert code.shape == (len(ids), 14*DAY)
    assert np.all(code[hands >= 0] == 10)
    act = np.where(hands >= 0, 16+hands, code)
    sleep, free, food = code == 13, code <= 10, np.isin(code, [11,12,14,15])
    assert (free | food | sleep).all()
    equal(free, z['free'])
    equal(sleep[:, -1], final.asleep)
    equal((sleep & ~np.column_stack([old.asleep, sleep[:, :-1]])).sum(1), flowers['sleeps'])
    check(life, paths=len(ids), survived=final.alive.sum(), slots=code.shape[1],
          min_energy=trace[..., 6].min(), flower_pages=flowers['learned'].sum(),
          replays=flowers['replays'].sum())
    order = np.argsort(ids)
    side, mate = z['side'], z['mate']
    if seed == EXAMPLE:
        equal(ids, [609])
        equal(mate, [-1])
        a = b = np.array([], dtype=int)
    else:
        a, b = order[::2], order[1::2]
        equal(mate[a], b)
        equal(mate[b], a)
        equal(z['a'], ids < ids[mate])
        equal(np.bincount(side[a]*2+side[b]), np.full(4, len(a)//4))
    layout = np.stack((ids, side, z['marks'], old.first))[:, order]
    equal(layouts.setdefault(seed, layout), layout)
    pos = z['before_position']
    centers = np.asarray(f.w.f.CFG['centers'])[side]
    inside = ((abs(G.X[pos]-centers[:, 0, None]) <= 1) &
              (abs(G.Y[pos]-centers[:, 1, None]) <= 1))
    seen = inside & inside[mate] & ~sleep & (mate[:, None] >= 0)
    equal(z['view'][..., 2], np.where(seen, z['marks'][mate,None], -1))
    personal(z, eye, seen, act, sleep)
    key = (str(seed), arm)
    for i in range(len(ids)) if seed != EXAMPLE else ():
        v = seen[i]
        check(daily.pop((*key, str(ids[i]))), partner=ids[mate[i]], seen=v.sum(),
              idle=(v & (act[i] == 10)).sum(), operating=(v & (hands[i] >= 0)).sum(),
              recalled=(z['recall'][i] >= 0).sum(), after_sleep=z['after_sleep'][i].sum(),
              sleep=sleep[i].sum(), food=food[i].sum(), leisure=free[i].sum(),
              min_energy=trace[i,:,6].min(), free=(v & free[i]).sum())
    repeat = eligible = triples = 0
    for i, j in zip(a, b):
        mutual = seen[i] & seen[j]
        available = mutual & free[i] & free[j]
        ticks = np.flatnonzero(mutual)
        days = []
        for run in np.split(ticks, np.flatnonzero(np.diff(ticks) > 1)+1):
            choices = run[available[run]]
            if len(choices):
                days.append(367 + choices[0]//DAY)
        starts = np.flatnonzero(np.convolve(available, [1,1,1], 'valid') == 3)
        repeat += len(set(days)) >= 2
        eligible += len(starts) > 0
        triples += len(starts)
        check(pairs.pop((*key, str(ids[i]))), b=ids[j], wa=side[i], wb=side[j],
              valid_days=len(set(days)), valid_segments=len(days), repeat_days=len(set(days)) >= 2,
              first_day=days[0] if days else -1, triples=len(starts), eligible=len(starts)>0,
              first_triple=starts[0] if len(starts) else -1, mutual_ticks=len(ticks),
              free_ticks=available.sum())
    return dict(seed=seed, arm=arm, paths=len(ids), pairs=len(a), repeat_days=repeat,
                eligible=eligible, triples=triples, seen=seen.sum(), recalled=(z['recall']>=0).sum(),
                idle=(seen & (act==10)).sum(), operating=(seen & (hands>=0)).sum(),
                survived=final.alive.sum(), min_energy=trace[...,6].min(), sleep=sleep.sum(),
                nights=flowers['sleeps'].sum(), food=food.sum(), leisure=free.sum())


def main(stage):
    check_snapshot(OUT/'A-plan.sha256')
    groups = GROUPS if stage == 'all' else {'initial': GROUPS['initial']}
    seeds = groups.get('all', GROUPS['initial']) + [EXAMPLE]
    life = table('life-initial', 'seed arm')
    if stage == 'all':
        life.update(table('life-confirm', 'seed arm'))
    pairs = table('pairs-'+stage, 'seed arm a')
    daily = table('daily-'+stage, 'seed arm identity')
    layouts = {}
    rows = [audit(s, arm, life.pop((str(s), arm)), pairs, daily, layouts)
            for s in seeds for arm in ARMS]
    assert not life and not pairs and not daily
    for name in (['initial', 'all'] if stage == 'all' else ['initial']):
        summary = table('summary-'+name, 'group arm metric')
        for group, subset in groups.items():
            if name == 'initial' and group != 'initial':
                continue
            for arm in ARMS+['all']:
                block = [r for r in rows if r['seed'] in subset and arm in ('all', r['arm'])]
                n = sum(r['pairs'] for r in block)
                for k in ('repeat_days', 'eligible', 'triples'):
                    row = summary[group, arm, k]
                    check(row, pairs=n//(len(ARMS) if arm=='all' else 1))
                    np.testing.assert_allclose(float(row['mean']), sum(r[k] for r in block)/n)
    csvout(OUT/'audit.csv', rows)
    print('Verified', len(rows), 'cohorts', sum(r['pairs'] for r in rows), 'paired histories')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'], default='all', nargs='?')
    main(parser.parse_args().stage)
