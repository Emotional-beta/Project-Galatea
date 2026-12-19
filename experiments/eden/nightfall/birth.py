"""002-I. Generate cohort 27019 from birth through the end of day 282."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from origins import holdout
from origins.holdout import birth, world

SEED = 27019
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
    continue_echo(arm)


def continue_echo(arm):
    sys.path.insert(0, str(HERE.parent / "echoes"))
    import echo

    assert echo.w is world and echo.T == 56 * world.DAY
    with patch.multiple(echo, OUT=OUT.parent), patch.dict(echo.CFG, new=SEED):
        p = echo.initial(SEED, arm)
        p.run(echo.T)
    name = f"end282-{world.key(SEED, arm)}"
    p.save(OUT / name)
    p = echo.Echo.load(OUT / name)
    assert (p.seed, p.arm, p.tick, p.width) == (SEED, arm, 282 * world.DAY, 93)
    world.np.testing.assert_array_equal(p.ids, birth.IDS)
    assert p.alive.all() and p.coupled.all() and (p.y.at == 96000 + p.tick * 600).all()
    world.np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                                     rtol=0, atol=1e-7)
    print(name, p.alive.sum(), p.tick, p.y.at[0], p.y.energy.min(), flush=True)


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
