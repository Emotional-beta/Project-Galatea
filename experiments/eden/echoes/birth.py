"""002-H. Generate cohort 26918 from birth through the end of day 226."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from origins import holdout
from origins.holdout import birth, world

SEED = 26918
OUT = HERE / "results" / "birth"
RAW = OUT / "life"
BIRTH = OUT / "birth"


def childhood_worker():
    birth.OUT, birth.SEED = BIRTH, SEED


def life(arm):
    with patch.multiple(world, RAW=RAW, OUT=OUT), patch.dict(world.CFG, new=SEED):
        world.run((SEED, arm))
        with patch.multiple(holdout, BIRTH=BIRTH, RAW=RAW, SEED=SEED):
            holdout.verify(arm)
    name = f"end226-{world.key(SEED, arm)}"
    (RAW / name).replace(OUT / name)
    p = world.Grove.load(OUT / name)
    assert (p.seed, p.arm, p.tick) == (SEED, arm, 226 * world.DAY)
    world.np.testing.assert_array_equal(p.ids, birth.IDS)
    assert p.alive.all() and (p.y.at == 96000 + p.tick * 600).all()
    print(arm, p.alive.sum(), p.tick, p.y.at[0], flush=True)


def main():
    assert SEED not in world.SEEDS and world.D0 + world.CFG["days"] == 226
    RAW.mkdir(parents=True, exist_ok=True)
    pool = partial(ProcessPoolExecutor, initializer=childhood_worker)
    # Childhood imports a different world module.
    with patch.dict(sys.modules), patch.multiple(birth, OUT=BIRTH, SEED=SEED, ProcessPoolExecutor=pool):
        sys.modules.pop("world")
        birth.run()
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(life, world.CFG["arms"]))


if __name__ == "__main__":
    main()
