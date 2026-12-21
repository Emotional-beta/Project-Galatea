"""Use the same pair of electrodes and clamps on the existing cooling trials."""
from study import OUT, write, ledger, seeds
from report import load, desc, subset
from samples import strip, stiffness, spanning
from sheet import network_conductance
from core import Rules
from copy import deepcopy
import numpy as np


def paths(seed, rule):
    w = strip(seed, rule, width=16, height=16, bonded=True)
    sites = np.arange(w.size)
    w.apply(sites, 10)
    w.step(96)
    yield 'hot', w
    cold = deepcopy(w)
    cold.apply(sites, 0, clamp=True)
    yield 'fast', cold.step(256)
    for tick in range(104, 353, 8):
        w.step(tick - w.tick)
        w.apply(sites, -1)
    w.apply(sites, 0, clamp=True)
    yield 'slow', w


def main():
    ref = strip(1, width=16, height=16, bonded=True)
    g0 = network_conductance(*ref.adjacency())
    k0 = stiffness(ref)
    assert abs(g0 - 16/15) < 1.e-10
    log = [f'full K={k0} G={g0}']
    old = {(int(r['seed']), r['arm'], r['stage']): r
           for r in load('sheet') if r['dose'] == '10'}
    rows = []
    for arm, rule in [('normal', Rules()), ('fixed', Rules(mobility=0))]:
        for s in seeds(2, 96):
            seed = int(s)
            for stage, w in paths(seed, rule):
                record = old[seed, arm, stage]
                data = ledger(w)
                assert all(int(record[key]) == x for key, x in data.items())
                k = stiffness(w)
                assert abs(k - float(record['k'])) < 1.e-10
                g = network_conductance(*w.adjacency())
                assert 0 <= g <= g0 + 1.e-10
                rows.append(dict(seed=seed, arm=arm, stage=stage, k=k, g=g,
                                 rel_k=k/k0, rel_g=g/g0, top_bottom=int(g > 0),
                                 left_right=int(spanning(w)), stiff=int(k > 0),
                                 passes_without_shear=int(g > 0 and k == 0), **data))
    assert len(rows) == len(old) == 576
    write('axis', rows)
    for arm in ('normal', 'fixed'):
        for stage in ('hot', 'fast', 'slow'):
            r = subset(rows, arm=arm, stage=stage)
            keys = ['top_bottom', 'left_right', 'stiff', 'passes_without_shear']
            counts = ' '.join(f'{k}={sum(d[k] for d in r)}' for k in keys)
            log.append(f'{arm} {stage} N={len(r)} {counts} ' + desc(r,'rel_k rel_g'))
    text = '\n'.join(log) + '\n'
    (OUT/'axis.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
