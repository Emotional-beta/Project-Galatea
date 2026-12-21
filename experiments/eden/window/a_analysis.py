"""Analyze windows from aligned pre-action positions. No new daily simulation."""
from collections import defaultdict
import sys
from common import (CFG, ARMS, np, DAY, GROUPS, OUT, EXAMPLE, token, readnp, save,
                    csvout, run_jobs, summarize, indices, interval, pairs, appearance)
from frames import action, EDGE, INSIDE, views_after_replay, X, Z
from encounters import measure
import visual_pages as visual


def count(begin, mask, free, asleep, edge, a, b):
    seen_a, seen_b = mask & ~asleep[a], mask & ~asleep[b]
    x = measure(begin, mask, seen_a, seen_b, free[a], free[b], edge[a], edge[b],
                asleep[a], asleep[b])
    x.update(zero=x['mutual_ticks'] == 0, no_free=x['free_ticks'] == 0,
             eligible=x['triples'] > 0, once=x['valid_days'] == 1,
             busy=x['mutual_ticks']-x['free_ticks'],
             both_leave=x['can_leave_ticks'] > 0)
    return x


def collect(job):
    s, arm = job
    z = readnp(OUT/'raw'/token(s, arm))
    begin = int(z['begin'])
    pos, free, mate, side = (z[k] for k in ('before_position', 'free', 'mate', 'side'))
    act = action(z['trace'], z['note'])
    sleep = act == 13
    a = np.flatnonzero(z['a'])
    b = mate[a]
    high = z['first']
    seen = z['view'][:, :, 2] >= 0
    rel = z['view'][:, :, 3:]
    at = INSIDE[side[:, None], pos]
    mutual = seen[a] & seen[b]
    # The replay uses the unseen actor's own trajectory and the current observer's position.
    same = views_after_replay(pos, sleep, side, mate, z['marks'])
    np.testing.assert_array_equal(same, z['view'])
    lag = views_after_replay(pos, sleep, side, mate, z['marks'], DAY)
    lag_seen = lag[:, :, 2] >= 0
    restricted = (np.arange(pos.shape[1]) >= DAY)
    controls = []
    for label, frames in [('solo', None), ('closed', None), ('a_only', seen & z['a'][:, None]),
                          ('b_only', seen & ~z['a'][:, None]), ('replay', same[..., 2] >= 0),
                          ('moving_object', same[..., 2] >= 0), ('live', seen), ('lag_day', lag_seen)]:
        v = frames if frames is not None else np.zeros_like(seen)
        sl = restricted if label == 'lag_day' else np.ones_like(restricted)
        controls.append(dict(seed=s, arm=arm, mode=label, pairs=len(a), ticks=sl.sum(),
                             geometric=(at[a] & at[b] & sl).sum(), seen_a=(v[a] & sl).sum(),
                             seen_b=(v[b] & sl).sum(), free_a=(v[a] & free[a] & sl).sum(),
                             free_b=(v[b] & free[b] & sl).sum(),
                             paired_frames=(v[a] & v[b] & sl).sum(),
                             any=(v & sl).any(1).sum()))
    out = {}
    for da, db, key in ((0, 0, ''), (0, 1, 'flip_b'), (1, 0, 'flip_a'), (1, 1, 'flip_both')):
        sites = side ^ np.where(z['a'], da, db)
        local = INSIDE[sites[:, None], pos]
        meet = local[a] & local[b]
        m = count(begin, meet, free, sleep, EDGE[sites[:, None], pos], a, b)
        if not key:
            out.update(m)
            np.testing.assert_array_equal(m['mutual_ticks'], mutual.sum(1))
        else:
            out[key] = m['repeat_days']
        ha, hb = sites[a] == high[a], sites[b] == high[b]
        for i, j in ((1, 1), (0, 0), (0, 1), (1, 0)):
            which = (ha == i) & (hb == j)
            for k in ('repeat_days', 'free_ticks', 'eligible'):
                v = out.setdefault(f'h{i}{j}_{k}', np.full(len(a), -1, int))
                assert (v[which] == -1).all()
                v[which] = m[k][which]
    assert all((v >= 0).all() for k, v in out.items() if k.startswith('h'))
    out['both_vs_one'] = out['h11_repeat_days']-(out['h10_repeat_days']+out['h01_repeat_days'])/2
    out['both_vs_none'] = out['h11_repeat_days']-out['h00_repeat_days']
    for flip, key in enumerate(('parallel', 'crossed')):
        meet = np.zeros_like(mutual)
        for j in (0, 1):
            meet |= INSIDE[j, pos[a]] & INSIDE[j ^ flip, pos[b]]
        m = count(begin, meet, free, sleep, EDGE[:, pos].any(0), a, b)
        for k in ('repeat_days', 'eligible', 'free_ticks'):
            out[key+'_'+k] = m[k]
    dist = np.abs(rel[a, :, 0])+rel[a, :, 1]
    np.testing.assert_array_equal(rel[a][mutual], rel[b][mutual])
    out['near_ticks'] = ((dist <= 3) & mutual).sum(1)
    out['same_clock'] = (seen & restricted).sum(1).reshape(-1)[a]+(seen & restricted).sum(1)[b]
    out['yesterday'] = lag_seen.sum(1)[a]+lag_seen.sum(1)[b]
    out['lag_diff'] = out['same_clock']-out['yesterday']
    out['remember_both'] = (z['recall'][a] >= 0).any(1) & (z['recall'][b] >= 0).any(1)
    out['after_sleep_both'] = z['after_sleep'][a].any(1) & z['after_sleep'][b].any(1)
    # People stay still when they operate tools too. Keep these cases separated.
    times = []
    for r in range(len(pos)):
        v = seen[r]
        hands = z['note'][r, :, 3] >= 0
        times.append(dict(seed=s, arm=arm, identity=z['ids'][r], partner=z['ids'][mate[r]],
            window=side[r], high=high[r], seen=v.sum(), recalled=(z['recall'][r] >= 0).sum(),
            after_sleep=z['after_sleep'][r].sum(), free=(v & free[r]).sum(),
            idle=(v & (act[r] == 10)).sum(), operating=(v & hands).sum(),
            moving=(v & (act[r] < 4)).sum(), sleep=sleep[r].sum(), leisure=free[r].sum(),
            food=np.isin(act[r], [11, 12, 14, 15]).sum(), min_energy=z['trace'][r,:,6].min()))
    rows = [dict(seed=s, arm=arm, a=int(z['ids'][u]), b=int(z['ids'][v]), wa=side[u],
                 wb=side[v], ha=high[u], hb=high[v], **{k: int(x[i]) if x.dtype.kind != 'f'
                 else float(x[i]) for k, x in out.items()}) for i, (u, v) in enumerate(zip(a, b))]
    return rows, times, controls


def story():
    # Presentation only. Two independently moving people, one delayed input path.
    for arm in ARMS:
        one = readnp(OUT/'raw'/token(EXAMPLE, arm))
        two = readnp(OUT/'raw'/token(12908, arm))
        q, = np.flatnonzero(two['ids'] == 5)
        pos = np.vstack((one['before_position'][0], two['before_position'][q]))
        act = np.vstack((action(one['trace'], one['note'])[0], action(two['trace'], two['note'])[q]))
        marks = np.array([one['marks'][0], two['marks'][q]])
        for k in [0, 1]:
            visible = views_after_replay(pos, act == 13, np.array([k, 0]), np.array([1, 0]), marks)
            _, record = visual.update(int(one['begin']), visible[:1], act[:1])
            save(OUT/'branches'/f'609-{arm}-{k}.npz', pos=pos, act=act, view=visible[:1], **record)


def main(stage):
    groups = {'initial': CFG['initial']} if stage == 'initial' else GROUPS
    seeds = groups.get('all', CFG['initial'])
    result = run_jobs(collect, [(s, a) for s in seeds for a in ARMS])
    rows, daily, control = [[r for j in result for r in j[i]] for i in range(3)]
    for key, data in zip(('pairs','daily','controls'), (rows,daily,control)):
        csvout(OUT/f'{key}-{stage}.csv', data)
    columns = [k for k in rows[0] if k not in ('seed','arm','a','b','wa','wb','ha','hb',
                                               'first_day','first_triple')]
    report = list(summarize(rows, columns, groups))
    csvout(OUT/f'summary-{stage}.csv', report)
    strata = []
    for group, subset in groups.items():
        x = [r for r in rows if r['seed'] in subset]
        unique = {}
        for r in x:
            p = (r['seed'], r['a'])
            cohort = unique.setdefault(p, [])
            if cohort:
                assert all(r[k] == cohort[0][k] for k in ('b','wa','wb','ha','hb'))
            cohort.append(r)
        assert all(len(h) == 3 for h in unique.values())
        print(group, len(unique), 'ever eligible', sum(any(r['eligible'] for r in h)
              for h in unique.values()), 'eligible histories', sum(r['eligible'] for r in x))
        for k in ('zero','repeat_days','repeat_sleep','eligible','h11_repeat_days','parallel_repeat_days',
                  'crossed_repeat_days','after_sleep_both','lag_diff'):
            r, = [r for r in report if r['group']==group and r['arm']=='all' and r['metric']==k]
            print(k, *[round(r[key], 5) for key in ('mean','lower','upper')])
        for name, field in [('tree_side',lambda r: int(r['ha']==r['hb'])),
                            ('high_at_window',lambda r:int(r['ha']==r['wa'])+int(r['hb']==r['wb'])),
                            ('whole',lambda r: 0)]:
            categories = defaultdict(list)
            for r in x:
                categories[field(r)].append(r)
            for level, subset_rows in categories.items():
                strata.append(dict(group=group, variable=name, value=level, paths=len(subset_rows),
                  **{k:sum(r[k] for r in subset_rows) for k in columns}))
    csvout(OUT/f'strata-{stage}.csv', strata)
    story()


if __name__ == '__main__':
    arg = sys.argv[1]
    if arg not in ('initial','all'):
        raise ValueError('Use initial or all')
    main(arg)
