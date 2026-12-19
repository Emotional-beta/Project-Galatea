"""Summarize each uninterrupted path once per period, including missed blooms."""
from concurrent.futures import ProcessPoolExecutor

from world import BLOCK, CFG, DAY, OUT, PERIOD, RAW, SEEDS, key, np, write_csv

GROUPS = {
    'all': CFG['main'] + [CFG['new']] + CFG['replication'],
    'old': CFG['main'],
    str(CFG['new']): [CFG['new']],
    'replication': CFG['replication'],
    '609': [CFG['example']],
}


def inspect_path(job):
    seed, arm = job
    token = key(seed, arm)
    end = RAW/f'end226-{token}'
    with np.load(end) as saved:
        ids = saved['ids']
        assert saved['alive'].all()
    parts = []
    for part in range(1, 5):
        with np.load(RAW/f'part{part}-{token}') as data:
            np.testing.assert_array_equal(data['ids'], ids)
            seen = data['sight'] >= 0
            wild = data['wild'] == 1
            touches = data['note'][..., 3] >= 0
            z = data['trace']
        assert z.shape == (len(ids), BLOCK, 16)
        act = z[..., 5]
        # The grid appends each new square ring after all existing cell IDs.
        parts.append(dict(
            alive=z[:, -1, 15] == 1,
            meals=((act == 11) | (act == 12)).sum(1),
            sleep=(act == 13).sum(1)*10,
            activity=touches.sum(1)*10,
            energy=z[..., 6].min(1),
            far=seen[..., 2:].any((1,2)),
            seen=seen.sum((1,2)),
            blooms=wild.sum((1,2)),
            observed=(wild & seen).sum((1,2)),
            beyond61=(z[..., 0] >= 61**2).any(1),
            beyond69=(z[..., 0] >= 69**2).any(1),
        ))
        del z, act
    return seed, end.stat().st_size, parts


def summarize(label, batches, part):
    lo, hi = (part-1, part) if part else (0, 4)
    days = (hi-lo)*PERIOD
    def values(field):
        return np.concatenate([np.stack([p[field] for p in parts[lo:hi]])
                               for _, _, parts in batches], axis=1)
    def reached(field):
        return values(field).any(0).sum()
    alive = values('alive')
    paths = alive.shape[1]
    path_days = paths*days
    seen = values('seen').sum()
    size = sum(size for _, size, _ in batches)
    return dict(group=label, part=part or 'all', first=115+lo*PERIOD, last=114+hi*PERIOD,
                paths=paths, ticks=path_days*DAY, alive=alive[-1].sum(),
                meals_per_day=values('meals').sum()/path_days,
                sleep_min_per_day=values('sleep').sum()/path_days,
                activity_min_per_day=values('activity').sum()/path_days,
                min_energy=values('energy').min(), far_paths=reached('far'),
                seen=seen, unseen=path_days*4-seen, wild=values('blooms').sum(),
                wild_seen=values('observed').sum(), beyond61_paths=reached('beyond61'),
                beyond69_paths=reached('beyond69'),
                end226_format=('single' if label == '609' else 'batch') if not part else '',
                end226_bytes=size if not part else '',
                end226_bytes_per_path=size/paths if not part else '')


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(inspect_path, [(s,a) for s in SEEDS for a in CFG['arms']]))
    rows = []
    for label, seeds in GROUPS.items():
        batches = [r for r in results if r[0] in seeds]
        rows.extend(summarize(label, batches, part) for part in range(5))
    write_csv(OUT/'life.csv', rows)
