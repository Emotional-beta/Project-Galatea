"""Replay cold stock, fast-forward an idle period, then apply a fresh heat pulse."""
from study import seeds, write, OUT, ledger
from report import load
from core import Rules
from dormant import can_sleep, advance
from diagnostic import after
from same_axis import paths
from copy import deepcopy
from time import perf_counter
from statistics import median
import numpy as np


def compare(a, b):
    for key, value in vars(a).items():
        other = getattr(b, key)
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, other), key
        else:
            assert value == other, key
    a.check()
    b.check()


def examples():
    old = {(int(r['seed']), r['arm']): r for r in load('repair') if r['batch']=='6'}
    for seed in seeds(6,128):
        for arm, dose in [('chosen', 8), ('high', 32)]:
            yield arm, int(seed), after(seed,dose), old[int(seed), arm]
    old = {(int(r['seed']), r['stage']): r for r in load('sheet')
           if r['arm']=='normal' and r['dose']=='10'}
    for seed in seeds(2,96):
        for stage, w in paths(int(seed), Rules()):
            if stage in ('fast', 'slow'):
                yield stage, int(seed), deepcopy(w), old[int(seed), stage]


def benchmark(state):
    # Exclude setup, compilation and one-time construction of jump powers.
    assert can_sleep(state)
    n = 10000
    direct, skip = deepcopy(state), deepcopy(state)
    advance(skip, n)
    direct.step(n)
    compare(direct, skip)
    manual, idle = [], []
    for _ in range(5):
        t = perf_counter()
        direct.step(n)
        manual.append(perf_counter()-t)
        t = perf_counter()
        advance(skip, n)
        idle.append(perf_counter()-t)
        compare(direct, skip)
    print(f'16x16, {n} ticks, median of 5 in ms, step {median(manual)*1000:.4f}, '
          f'advance {median(idle)*1000:.4f} (local timing only)')


def main():
    rows = []
    sample = None
    for arm, seed, w, row in examples():
        assert all(int(row[k]) == v for k,v in ledger(w).items())
        asleep = can_sleep(w)
        assert w.h.sum() == 0
        if asleep and sample is None:
            sample = deepcopy(w)
        before_ids = w.ids.copy()
        before_b = w.b.copy()
        direct = deepcopy(w)
        advance(w,512)
        direct.step(512)
        compare(w,direct)
        displaced = int(np.count_nonzero(w.ids != before_ids))
        changes = int(np.count_nonzero(w.b != before_b))
        if asleep:
            assert displaced == changes == 0
        for a in [w, direct]:
            a.apply([7*a.width+7], 12)
        assert not can_sleep(w)
        advance(w, 32)
        direct.step(32)
        compare(w, direct)
        rows.append(dict(arm=arm, seed=seed, asleep=int(asleep),
                         moved_after_wait=displaced, changed_edges=changes, **ledger(w)))
    assert len(rows) == 448
    write('rest', rows)
    log = []
    for arm in ('chosen','high','fast','slow'):
        block = [r for r in rows if r['arm']==arm]
        log.append(f'{arm} n={len(block)} sleep={sum(r["asleep"] for r in block)} '
                   f'changed_ids={sum(r["moved_after_wait"]>0 for r in block)} '
                   f'changed_edges={sum(r["changed_edges"]>0 for r in block)}')
    log.append(f'{len(rows)} matched after 512 ticks and again after pulse + 32 ticks.')
    text = '\n'.join(log)+'\n'
    (OUT/'rest.txt').write_text(text, encoding='utf-8')
    print(text, flush=True)
    benchmark(sample)


if __name__ == '__main__':
    main()
