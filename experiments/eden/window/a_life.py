"""The main A history, including the two private journals. See PROTOCOL.md."""
import argparse
from time import perf_counter
from common import (f, np, HERE, OUT, CFG, DAY, ARMS, GROUPS, EXAMPLE, run_jobs,
                    snapshot, check_snapshot, token, save, digest, csvout)
from frames import WindowTape, action, views_after_replay
import visual_pages as visual

STEPS = CFG['days']*DAY
LOCK = OUT/'A-plan.sha256'


def inputs():
    return [HERE/name for name in ('PROTOCOL.md', 'config.json', 'common.py', 'frames.py',
            'flowers.py', 'encounters.py', 'visual_pages.py', 'a_life.py')]


def verify_order(seed, arm, tape, final, minds, state, record):
    """An extra copy swaps the order and closes the glass. Rebuild the open views too."""
    p, saved = f.load(seed, arm)
    rev = np.arange(len(p.ids))[::-1]
    p = p.select(rev)
    saved = {k: v[rev] for k, v in saved.items() if k != 'body_sha256'}
    other = WindowTape(p, STEPS, allow=False).capture(p)
    other.audit()
    assert (other.view[..., 2] == -1).all()
    for name in ('trace', 'obs', 'note', 'before_position', 'free'):
        np.testing.assert_array_equal(getattr(other, name)[rev], getattr(tape, name))
    updated, _ = f.advance(p, saved, other)
    for k in updated:
        np.testing.assert_array_equal(updated[k][rev], minds[k])
    for x, y in ((p, final), (p.y, final.y)):
        for name, arr in vars(x).items():
            if isinstance(arr, np.ndarray) and name != '_random':
                # Touch.r is a local array index rebuilt by select(), not a birth attribute.
                if x is p.y and name == 'r':
                    np.testing.assert_array_equal(arr, np.arange(len(p.ids)))
                else:
                    np.testing.assert_array_equal(arr[rev], getattr(y, name))
    test = views_after_replay(other.before_position, other.trace[..., 5] == 13, other.side,
                              other.mate, other.marks)
    np.testing.assert_array_equal(test[rev], tape.view)
    restored, check = visual.update(other.begin, test, action(other.trace, other.note))
    for d, reference in ((restored, state), (check, record)):
        for k, x in d.items():
            np.testing.assert_array_equal(x[rev] if x.ndim else x, reference[k])
    # Compare also with the unmodified solo recorder, without a window callback.
    solo, _ = f.load(seed, arm)
    old = f.Tape(solo, STEPS).capture(solo)
    for name in ('trace', 'obs', 'note'):
        np.testing.assert_array_equal(getattr(old, name), getattr(tape, name))


def run(job):
    seed, arm = job
    start = perf_counter()
    check_snapshot(LOCK)
    p, m = f.load(seed, arm)
    assert p.tick == CFG['start']*DAY and p.width == CFG['width']
    assert p.mode == 'steady' and p.burn == .5 and p.stride == 8 and p.alive.all()
    assert p.coupled.all() and p.retuned
    original = (p.first.copy(), p.tree.copy(), p.layout.copy())
    tape = WindowTape(p, STEPS).capture(p)
    tape.audit()
    for old, current in zip(original, (p.first, p.tree, p.layout)):
        np.testing.assert_array_equal(old, current)
    minds, study = f.advance(p, m, tape)
    act = action(tape.trace, tape.note)
    replay = views_after_replay(tape.before_position, act == 13, tape.side, tape.mate, tape.marks)
    np.testing.assert_array_equal(replay, tape.view)
    state, record = visual.update(tape.begin, tape.view, act)
    assert (record['recall'] < tape.begin+np.arange(STEPS)).all()
    order_test = (seed, arm) in [(12908, 'stable'), (27019, 'change'), (12301, 'replay')]
    if order_test:
        verify_order(seed, arm, tape, p, minds, state, record)
    name = token(seed, arm)
    f.save(p, minds, OUT, name)
    body_hash = digest(OUT/'body'/name)
    save(OUT/'eyes'/name, ids=p.ids, body_hash=body_hash, side=tape.side, marks=tape.marks,
         mate=tape.mate, **state)
    save(OUT/'flowers'/name, **study)
    save(OUT/'raw'/name, **{k: v for k, v in vars(tape).items() if isinstance(v, np.ndarray)},
         first=p.first, begin=tape.begin, **record)
    duration = perf_counter()-start
    print('end', name, len(p.ids), round(duration, 2), flush=True)
    return dict(seed=seed, arm=arm, paths=len(p.ids), slots=STEPS, survived=p.alive.sum(),
                min_energy=tape.trace[..., 6].min(), flower_pages=study['learned'].sum(),
                replays=study['replays'].sum(), order_test=int(order_test), seconds=round(duration,2),
                body_sha256=body_hash, minds_sha256=digest(OUT/'minds'/name),
                eyes_sha256=digest(OUT/'eyes'/name), raw_sha256=digest(OUT/'raw'/name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'initial', 'confirm', 'all'])
    parser.add_argument('--workers', type=int, default=CFG['workers'])
    args = parser.parse_args()
    if args.stage == 'plan':
        if LOCK.exists():
            check_snapshot(LOCK)
        else:
            snapshot(LOCK, inputs())
        return
    check_snapshot(LOCK)
    seeds = []
    if args.stage in ('all', 'initial'):
        seeds += GROUPS['initial']+[EXAMPLE]
    if args.stage in ('all', 'confirm'):
        seeds += GROUPS['check']+GROUPS['replication']
    rows = run_jobs(run, [(s, a) for s in seeds for a in ARMS], args.workers)
    csvout(OUT/f'life-{args.stage}.csv', rows)


if __name__ == '__main__':
    main()
