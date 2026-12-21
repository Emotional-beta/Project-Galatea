"""Continue both lives. Closed, one-way and movie histories never replace the live state."""
from time import perf_counter
import argparse
from motion import (f, np, CFG, ROOT, OUT, STEPS, SPLIT, GROUPS, EXAMPLE, token,
                    snapshot, check_snapshot, start, TwoWindows, update, save, readnp,
                    digest, csvout, run_jobs, ARMS, DAY, SITE, KEY, view_key)
LOCK = OUT/'B-plan.sha256'


def inspect(t, z, source):
    pos, mate, side = z['pos'], t.mate, t.side
    q = pos if source is None else source
    here = SITE[pos]
    remote = SITE[q[mate]]
    visible = (here >= 0) & (remote >= 0) & (mate[:,None] >= 0)
    visible &= ((here ^ remote) == (side ^ side[mate])[:, None])
    visible &= t.enabled[:, None] & (z['act'] != 13)
    np.testing.assert_array_equal(view_key(z['view']), np.where(visible, KEY[q[mate]], 9))
    turning = z['raw_dir'] >= 0
    assert (z['act'][turning] < 4).all()
    if t.mode == 'fixed':
        np.testing.assert_array_equal(z['act'][turning], z['raw_dir'][turning])
    np.testing.assert_allclose(z['probs'][turning].sum(1), 1, atol=2e-7, rtol=0)
    assert t.h.sum()-t.h0.sum() == (visible & turning).sum()


def run(job):
    seed, arm, mode = job
    check_snapshot(LOCK)
    time = perf_counter()
    name = token(seed, arm)
    p, m, state = start(seed, arm)
    fixed = OUT/'raw'/'fixed'/name
    source = None
    if mode == 'replay':
        with np.load(fixed, allow_pickle=False) as film:
            np.testing.assert_array_equal(film['ids'], p.ids)
            source = film['pos']
    t = TwoWindows(p, STEPS, state, mode, source)
    t.advance(p)
    z = t.compressed()
    inspect(t, z, source)
    if mode in ('one_a', 'one_b'):
        with np.load(fixed, allow_pickle=False) as film:
            for k in ('act','pos','energy'):
                np.testing.assert_array_equal(z[k][~t.enabled], film[k][~t.enabled])
    if mode == 'live':
        minds, study = f.advance(p, m, t)
        eyes, record = update(t.begin, z['view'], z['act'], state)
        f.save(p, minds, OUT, name)
        save(OUT/'eyes'/name, ids=p.ids, mate=t.mate, marks=t.marks, side=t.side,
             body_hash=digest(OUT/'body'/name), h=t.h, **eyes)
        save(OUT/'raw'/'full'/name, trace=t.trace, note=t.note, obs=t.obs,
             start=t.start, asleep=t.asleep, **record, **study)
    save(OUT/'raw'/mode/name, **z)
    elapsed = perf_counter()-time
    print('end', mode, name, len(p.ids), round(elapsed, 1), flush=True)
    return dict(seed=seed, arm=arm, mode=mode, persons=len(p.ids), slots=STEPS,
                lowest=z['energy'].min(), survived=p.alive.sum(), seconds=round(elapsed, 2),
                digest=digest(OUT/'raw'/mode/name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers', type=int, default=CFG['workers'])
    parser.add_argument('--mode', choices=CFG['conditions'])
    args = parser.parse_args()
    if args.stage == 'plan' and not LOCK.exists():
        snapshot(LOCK, [ROOT/n for n in ('b_life.py','config.json','motion.py','PROTOCOL.md',
                                          'forecast.py','FORECAST.md')])
    check_snapshot(LOCK)
    if args.stage == 'plan':
        return
    seeds = []
    if args.stage in ('all','initial'):
        seeds += GROUPS['initial']+[EXAMPLE]
    if args.stage in ('all','confirm'):
        seeds += GROUPS['check']+GROUPS['replication']
    for mode in ([args.mode] if args.mode else CFG['conditions']):
        jobs = [(s, a, mode) for s in seeds for a in ARMS if s != EXAMPLE or mode == 'live']
        rows = run_jobs(run, jobs, args.workers)
        csvout(OUT/f'life-{args.stage}-{mode}.csv', rows)


if __name__ == '__main__':
    main()
