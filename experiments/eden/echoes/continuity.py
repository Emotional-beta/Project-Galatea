"""Extract one-person Echo checkpoints and verify them against the paired recordings."""
import csv
from io import BytesIO

from echo import DAY, OUT, RAW, START, T, Echo, mem, np, source, w

PEOPLE = OUT / 'people'
G_FIELDS = ('recent', 'when', 'link_count', 'link_score', 'exposures')


def examples():
    people = [(12301, a, 609) for a in w.CFG['arms']]
    people.extend([(26505, 'replay', 66), (12908, 'replay', 283), (26918, 'stable', 0)])
    with (OUT/'motion_paths.csv').open(encoding='utf-8-sig', newline='') as f:
        cases = [r for r in csv.DictReader(f) if int(r['seed']) in w.CFG['main']
                 and r['route_diff_now'] == '1']
    for row in (cases[0], min(cases, key=lambda r: int(r['route_step']))):
        people.append((int(row['seed']), row['arm'], int(row['id'])))
    people.append((12908, 'stable', 290))  # Live flash after the first step of day 283.
    return list(dict.fromkeys(people))


def one(batch, identity, tick):
    row, = np.flatnonzero(batch.ids == identity)
    assert batch.tick == tick
    return batch.select(row)


def sizes(path, fields):
    # Count each serialized payload once. Zero-dimensional metadata includes version.
    with np.load(path, allow_pickle=False) as data:
        parts = dict(data)
    arrays = sum(x.nbytes for x in parts.values() if x.ndim)
    scalars = sum(x.nbytes for x in parts.values() if not x.ndim)
    return dict(array_bytes=arrays, scalar_bytes=scalars, finger_bytes=parts['finger'].nbytes,
                memory_bytes=sum(parts[k].nbytes for k in fields))


def same_state(p, q):
    # Daily random draws are regenerated from seed, identity, day and slot on reload.
    for a, b in ((p, q), (p.y, q.y)):
        keys = vars(a).keys() - {'y', '_date', '_random'}
        assert keys == vars(b).keys() - {'y', '_date', '_random'}
        for k in keys:
            x, y = getattr(a, k), getattr(b, k)
            if isinstance(x, np.ndarray):
                assert x.dtype == y.dtype and np.array_equal(x, y), (p.tick, k)
            else:
                assert x == y, (p.tick, k)


def resume(p):
    # Prefer a live cue, otherwise save at midday. Follow both copies across dawn.
    for _ in range(DAY//2):
        p.step()
        if p.flash[0, 0]:
            break
    slot, ttl = p.tick % DAY, int(p.flash[0, 0])
    buf = BytesIO()
    p.save(buf)
    buf.seek(0)
    q = Echo.load(buf)
    same_state(p, q)
    for _ in range(DAY):
        np.testing.assert_array_equal(p.step(), q.step())
        same_state(p, q)
    assert q.alive.all()
    return dict(reload_day=283, reload_slot=slot, flash_remaining=ttl,
                matched_state_trace_steps=DAY)


def verify(g, h, token, identity):
    mid = one(Echo.load(RAW/f'end254-{token}'), identity, START+T//2)
    with np.load(RAW/f'run-{token}') as tape:
        row, = np.flatnonzero(tape['ids'] == identity)
        target = tape['trace'][row, T//2:T//2+DAY].copy()
        mute = tape['mute'][row, :2*DAY].copy()
        quiet = tape['quiet'][row, :2*DAY].copy()
    np.testing.assert_array_equal(mid.run(DAY)[0], target)
    # Grove keeps its own morning forecast and 77-wide map.
    observed = np.empty_like(mute)
    notes = np.empty_like(quiet)
    for t in range(len(mute)):
        observed[t] = g.step()[0]
        notes[t] = g.latest[0]
    np.testing.assert_array_equal(observed, mute)
    np.testing.assert_array_equal(notes, quiet)
    return dict(day255_matched_trace_steps=len(target), grove_mute_start_day=227,
                grove_mute_matched_trace_steps=len(mute), grove_mute_matched_note_steps=len(notes),
                action_diffs=np.count_nonzero(observed[:, 5] != mute[:, 5]),
                max_energy_error=np.max(abs(observed[:, 6]-mute[:, 6])), **resume(h))


def main():
    PEOPLE.mkdir(exist_ok=True)
    people, checks = [], []
    for seed, arm, identity in examples():
        case = dict(seed=seed, arm=arm, id=identity)
        token = w.key(seed, arm)
        path = PEOPLE/f'end282-{arm}-{seed}-{identity}.npz'
        h = one(Echo.load(RAW/f'end282-{token}'), identity, START+T)
        assert h.coupled.all()
        h.save(path)
        loaded = Echo.load(path)
        same_state(h, loaded)
        g = one(w.Grove.load(source(seed, arm)), identity, START)
        buf = BytesIO()
        g.save(buf)
        buf.seek(0)
        info = dict(case, file=path.relative_to(OUT).as_posix(), h_npz_bytes=path.stat().st_size,
                    g_npz_bytes=buf.getbuffer().nbytes)
        for prefix, archive, fields in [('h', path, mem.FIELDS), ('g', buf, G_FIELDS)]:
            info.update({f'{prefix}_{k}': v for k, v in sizes(archive, fields).items()})
        assert info['h_memory_bytes'] == 118
        people.append(info)
        checks.append(dict(case, **verify(g, loaded, token, identity)))
        print(path.name, checks[-1], flush=True)
    assert any(c['flash_remaining'] for c in checks)
    w.write_csv(OUT/'people.csv', people)
    w.write_csv(OUT/'continuity.csv', checks)


if __name__ == '__main__':
    main()
