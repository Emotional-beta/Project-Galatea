"""Rebuild the independent 26817 cohort. Keep every archive under holdout/."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from origins import birth
sys.path.insert(0, str(HERE))
import world
import bed
from world import DAY, np

SEED = 26817
OUT = HERE / 'results' / 'holdout'
RAW = OUT / 'life'
BIRTH = OUT / 'birth'


def birth_worker():
    # Windows spawns fresh Python interpreters for the three childhood arms.
    birth.OUT, birth.SEED = BIRTH, SEED


def verify(arm):
    token = world.key(SEED, arm)
    p = world.Grove.load(BIRTH / f'end114-{token}')
    assert (p.seed, p.arm, p.tick) == (SEED, arm, 114*DAY)
    np.testing.assert_array_equal(p.ids, birth.IDS)
    for b in range(1, 1 + world.CFG['days'] // world.PERIOD):
        day = world.D0 + b*world.PERIOD
        q = world.Grove.load(RAW / f'end{day}-{token}')
        assert (q.seed, q.arm, q.tick) == (SEED, arm, day*DAY)
        assert q.alive.all() and q.tick == p.tick + world.BLOCK
        np.testing.assert_array_equal(q.y.at, p.y.at + 600*world.BLOCK)
        np.testing.assert_array_equal(q.ids, p.ids)
        np.testing.assert_array_equal(q.layout, p.layout)
        with np.load(RAW / f'part{b}-{token}') as z:
            np.testing.assert_array_equal(z['ids'], p.ids)
            np.testing.assert_array_equal(z['start'], p.y.pos)
            np.testing.assert_array_equal(z['initial_state'], p.estate)
            np.testing.assert_array_equal(z['finger'][:, 0], p.finger)
            np.testing.assert_array_equal(z['state'][:, -1], q.estate)
            trace = z['trace']
            assert trace.shape == (len(q.ids), world.BLOCK, 16)
            np.testing.assert_array_equal(trace[:, -1, 0], q.y.pos)
            np.testing.assert_array_equal(trace[:, -1, 6], q.y.energy)
            np.testing.assert_array_equal(trace[:, 0, 6],
                np.minimum(96, p.y.energy + trace[:, 0, 12] - p.burn))
        p = q
    assert p.tick == 226*DAY


def life(arm):
    with patch.multiple(world, RAW=RAW, OUT=OUT), patch.dict(world.CFG, new=SEED), \
         patch.multiple(bed, RAW=RAW, OUT=OUT):
        world.run((SEED, arm))
        verify(arm)
        return bed.replay((SEED, arm))


def main():
    assert SEED not in world.SEEDS
    RAW.mkdir(parents=True, exist_ok=True)
    pool = partial(ProcessPoolExecutor, initializer=birth_worker)
    # A childhood dependency also imports a sibling called world.
    with patch.dict(sys.modules), patch.multiple(birth, OUT=BIRTH, SEED=SEED, ProcessPoolExecutor=pool):
        sys.modules.pop("world")
        birth.run()
    with ProcessPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(life, world.CFG['arms']))
    world.write_csv(OUT / 'bed.csv', list(bed.summarize(str(SEED), results)))
    world.write_csv(OUT / 'bed_events.csv', [e for *_, events in results for e in events])
    assert not any('26707' in p.name for p in OUT.rglob('*'))
    print('26817 ready', flush=True)


if __name__ == '__main__':
    main()
