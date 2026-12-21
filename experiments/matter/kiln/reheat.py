"""Fresh cases for COLD.md. Compare postponing motion with deleting it."""
from study import seeds, write, OUT, ledger
from cold import ColdSample
from core import Rules
from rest_study import compare
from same_axis import paths
from samples import strip, stiffness
from sheet import network_conductance
from copy import deepcopy
import numpy as np


def reheat(w):
    cells = np.arange(w.size)
    w.apply(cells, 6)
    w.step(96)
    for _ in range(32):
        w.step(8)
        w.apply(cells, -1)
    w.apply(cells, 0, True)
    w.check()
    return w


def trial(seed, ref):
    start = next(w for stage,w in paths(seed,Rules()) if stage=='fast')
    sample = ColdSample(start)
    a = sample.read(512)
    actual = deepcopy(start).step(512)
    assert a.tick == actual.tick and a.links == int(actual.b.sum())
    assert abs(a.k - stiffness(actual)) < 1e-10
    assert abs(a.g - network_conductance(*actual.adjacency())) < 1e-10
    replay = sample.snapshot(512)
    compare(replay,actual)
    # Give the immobile control exactly the same next event and clock.
    frozen = deepcopy(start)
    frozen.rng = actual.rng
    frozen.tick = actual.tick
    changed_ids = int(np.count_nonzero(frozen.ids != actual.ids))
    changed_sites = int(np.count_nonzero(frozen.z != actual.z))
    changed_edges = int(np.count_nonzero(frozen.b != actual.b))
    reheat(actual)
    reheat(replay)
    reheat(frozen)
    compare(actual, replay)
    assert actual.rng==frozen.rng and actual.tick==frozen.tick
    k = stiffness(actual)/ref
    g = network_conductance(*actual.adjacency())*15/16
    k2 = stiffness(frozen)/ref
    g2 = network_conductance(*frozen.adjacency())*15/16
    if not changed_sites and not changed_edges:
        assert abs(k-k2) < 1e-10 and abs(g-g2) < 1e-10
    return dict(seed=seed, can_skip=int(sample.can_skip), before_k=a.k/ref,
                before_g=a.g*15/16, moved=changed_ids, changed_sites=changed_sites,
                changed_edges=changed_edges, correct_k=k, frozen_k=k2, abs_k=abs(k2-k),
                correct_g=g, frozen_g=g2, abs_g=abs(g2-g), frozen_residual=frozen.residual(),
                **ledger(actual))


def main():
    ref = stiffness(strip(1, width=16, height=16, bonded=True))
    rows = [trial(int(seed), ref) for seed in seeds(9,96)]
    write('reheat', rows)
    log = [f'{len(rows)} cases: three cold readings matched, snapshot and reheated state matched.']
    for key in ['can_skip','moved','changed_sites','changed_edges']:
        log.append(f'{key}>0 {sum(r[key]>0 for r in rows)}')
    rng = np.random.default_rng([73943,9])
    idx = rng.integers(len(rows),size=(5000,len(rows)))
    for suffix in 'kg':
        x = np.array([r['correct_'+suffix] for r in rows])
        y = np.array([r['frozen_'+suffix] for r in rows])
        err = np.abs(x-y)
        low, high = np.percentile(err[idx].mean(axis=1), [2.5,97.5])
        log.append(f'{suffix} correct={x.mean():.6f} frozen={y.mean():.6f} '
                   f'frozen-correct={(y-x).mean():.6f} absolute={err.mean():.6f} '
                   f'[{low:.6f},{high:.6f}] affected={sum(err>1e-8)} over0.10={sum(err>.1)} '
                   f'max={err.max():.6f} seed={rows[err.argmax()]["seed"]}')
    text = '\n'.join(log)+'\n'
    (OUT/'reheat.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
