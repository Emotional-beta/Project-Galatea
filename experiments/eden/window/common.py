"""Utilities for the paired life experiments. One row is always a resident."""
from pathlib import Path
import csv
import json
import os
import sys
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flowers as f
import numpy as np

CFG = json.loads((HERE/'config.json').read_text(encoding='utf8'))
OUT = HERE/'results'
DAY = f.DAY
ARMS = CFG['arms']
EXAMPLE = CFG['example']
ALL = [s for s, a in f.jobs() if a == ARMS[0] and s != EXAMPLE]
GROUPS = {'initial': CFG['initial'], 'check': CFG['check'],
          'replication': [s for s in ALL if s not in CFG['initial']+CFG['check']], 'all': ALL}
G = f.w.grid(CFG['width'])


def token(seed, arm):
    return f'{arm}-{seed}.npz'


def run_jobs(proc, jobs, workers=None):
    if len(jobs) <= 1 or workers == 1:
        return list(map(proc, jobs))
    with ProcessPoolExecutor(max_workers=workers or CFG['workers']) as pool:
        return list(pool.map(proc, jobs))


def readnp(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def save(path, **values):
    path.parent.mkdir(exist_ok=True, parents=True)
    if any(np.asarray(v).dtype.hasobject for v in values.values()):
        raise ValueError('Nonportable object column')
    with path.with_suffix('.part').open('wb') as stream:
        np.savez_compressed(stream, **values)
    path.with_suffix('.part').replace(path)


def csvout(path, rows):
    rows = list(rows)
    path.parent.mkdir(exist_ok=True, parents=True)
    f.w.write_csv(path, rows)


def digest(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def snapshot(path, files):
    text = ''.join(f'{digest(p)}  {p.relative_to(HERE.parent)}\n' for p in sorted(files))
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text, encoding='utf8')


def check_snapshot(path):
    for row in path.read_text(encoding='utf8').splitlines():
        sha, rel = row.split('  ', 1)
        if digest(HERE.parent/rel) != sha:
            raise ValueError(f'Input changed since preregistration: {rel}')


def pairs(seed, ids):
    """Directions are by increasing birth ID. The same map works for any row permutation."""
    order = np.argsort(ids)
    if seed == EXAMPLE:
        assert ids.tolist() == [609]
        return np.array([-1]), np.array([0]), np.array([False])
    assert len(ids) % 8 == 0 and len(np.unique(ids)) == len(ids)
    blocks = order.reshape(-1, 2)
    mate = np.empty_like(order)
    mate[order] = blocks[:, ::-1].ravel()
    side = np.empty_like(order)
    rng = np.random.default_rng([CFG['window_seed'], seed])
    combination = rng.permutation(len(blocks)) % 4
    side[blocks[:, 0]], side[blocks[:, 1]] = combination//2, combination%2
    return mate, side, ids < ids[mate]


def appearance(seed, ids):
    # A visible marking, drawn independently. Collisions are intentional.
    return np.array([np.random.default_rng([CFG['appearance_seed'], seed, int(i)]).integers(16)
                     for i in ids], 'i1')


def indices(seed, ids, other):
    if not np.array_equal(ids, other):
        raise ValueError(f'{seed}: personal rows have different identifiers')


def interval(blocks, draws=CFG['draws'], seed=CFG['bootstrap_seed']):
    """Stratified pairs bootstrap of a mean. Rows = birth pairs; columns = metrics."""
    rng = np.random.default_rng(seed)
    x = np.concatenate(blocks)
    n = len(x)
    boots = np.zeros((draws, x.shape[1]))
    for a in blocks:
        for i in range(0, draws, 500):
            count = min(500, draws-i)
            w = rng.multinomial(len(a), np.full(len(a), 1/len(a)), size=count)
            boots[i:i+count] += w @ a
    lo, hi = np.percentile(boots/n, [2.5, 97.5], axis=0)
    return x.mean(0), lo, hi


def summarize(rows, keys, groups=GROUPS):
    """Rows per birth pair and childhood, identified by seed, a, arm."""
    by_pair = {}
    for r in rows:
        key = (int(r['seed']), int(r['a']))
        arms = by_pair.setdefault(key, {})
        if r['arm'] in arms:
            raise ValueError('Multiple rows per pair/arm')
        arms[r['arm']] = [float(r[k]) for k in keys]
    arrays = {}
    for (seed, _), data in sorted(by_pair.items()):
        arrays.setdefault(seed, []).append([data[arm] for arm in ARMS])
    for group, seeds in groups.items():
        blocks = [np.array(arrays[s]) for s in seeds]
        n = sum(map(len, blocks))
        for i, arm in enumerate(ARMS+['all']):
            x = [a.mean(1) if arm == 'all' else a[:, i] for a in blocks]
            center, lo, hi = interval(x)
            for j, key in enumerate(keys):
                yield dict(group=group, arm=arm, pairs=n, metric=key,
                           mean=center[j], lower=lo[j], upper=hi[j])
