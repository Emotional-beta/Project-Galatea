"""002-G. Rebuild the new cohort from birth through 002-F day 114 in place."""
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "meadow"))
sys.path.insert(0, str(HERE.parents[1]))
import meadow as m
from garden import DAY, np, write_csv

OUT = HERE / "results" / "birth"
SEED = 26707
IDS = np.arange(96)


def continue_arm(arm):
    import audit

    token = m.key(SEED, arm)
    weather = np.array([m.habitat.weather_at(t) for t in range(2 * m.LENGTH)])
    rows = []
    with patch.multiple(m, OUT=OUT.parent, RAW=OUT), patch.dict(m.CFG, new=SEED):
        p = m.initial(SEED, arm)
        np.testing.assert_array_equal(p.ids, IDS)
        for name, day, old_day, width in zip(("early", "keep"), (100, 114), (58, 65),
                                             m.CFG["widths"], strict=True):
            # Preserve the earlier garden traces with the same branch names.
            (OUT / f"{name}-{token}").replace(OUT / f"{name}{old_day}-{token}")
            if name == "keep":
                p.expand(width)
            start = deepcopy(p)
            m.episode(p, name)
            p = m.Meadow.load(OUT / f"end{day}-{token}")
            with np.load(OUT / f"{name}-{token}") as data:
                np.testing.assert_array_equal(data["ids"], IDS)
                np.testing.assert_array_equal(data["layout"], start.layout)
                np.testing.assert_array_equal(data["start"], start.y.pos)
                assert data["first"] == start.tick - m.BASE
                trace, note, state = (data[k] for k in ("trace", "note", "state"))
            # branch() also advances the final archive one tick. Use its checks directly.
            act, prev = audit.body(start, p, trace)
            r, t = audit.choices(start, trace, note, act, prev)
            audit.courtyard(start, p, state, note, r, t, weather)
            assert (p.seed, p.arm, p.tick, p.width) == (SEED, arm, day * DAY, width)
            np.testing.assert_array_equal(p.ids, IDS)
            np.testing.assert_array_equal(p.layout, start.layout)
            assert p.alive.all() and (p.y.at == 96000 + p.tick * 600).all()
            rows.append(dict(seed=SEED, arm=arm, day=day, width=width, n=len(p.ids),
                             alive=int(p.alive.sum()), min_energy=p.y.energy.min(),
                             tick=p.tick, seconds=p.y.at[0]))
            print(rows[-1], flush=True)
    return rows


def run():
    from eden.meadow import birth as previous
    build_history = previous.history.run

    def through_day72():
        build_history()
        # Day 79 would overwrite the original days 45–51 trace.
        for arm in m.CFG["arms"]:
            token = m.key(SEED, arm)
            (OUT / f"life-{token}").replace(OUT / f"life51-{token}")

    with patch.multiple(previous, OUT=OUT, SEED=SEED, IDS=IDS), \
         patch.object(previous.history, "run", through_day72):
        previous.run()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for group in pool.map(continue_arm, m.CFG["arms"]) for row in group]
    write_csv(OUT / "audit114.csv", rows)


if __name__ == "__main__":
    run()
