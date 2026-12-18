"""Single-life, paired continuations of Eden 001-C half."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "adaptation"))
from verify_baseline import initialize

PILOT = 12200
SEEDS = range(12201, 12209)
PLANS = dict(cluster=(4, 5, 6, 16, 17, 18), scatter=(3, 6, 9, 12, 15, 18), natural=())
MODES = ("stable", "once", "reverse")
START, STOP, ADULT, END = 256, 496, 560, 816


def develop(b, plan):
    e = b.env
    d = {k: np.zeros(b.n, np.int32) for k in
         ("opportunities", "misses", "last_miss", "wash_good", "wash_delivered", "growth_alt")}
    custom = np.ndim(plan)==2
    calendar = np.asarray(plan) if custom else np.isin(np.arange(STOP - START + 2), plan)
    if custom:
        assert calendar.shape==(b.n,STOP-START+2) and calendar.dtype==bool
    while e.t < STOP:
        # Only this swallow can lose nutrition. The other color never gains any.
        b.omitted.fill(False)
        index = d["opportunities"] + 1
        drop = calendar[np.arange(b.n),index] if custom else calendar[index]
        _, held, _ = b.step("once", drop)
        old = e.swallowed & (held == b.original)
        d["opportunities"] += old
        d["growth_alt"] += e.swallowed & ~old
        d["misses"] += b.omitted
        d["last_miss"][b.omitted] = e.t
        assert np.array_equal(e.good, old & ~b.omitted)
    b.omitted.fill(False)
    e.food[:] = b.original
    d.update(grown=e.alive.copy(), growth_energy=e.energy.copy())
    while e.t < ADULT:
        b.step()
        d["wash_good"] += e.good
        d["wash_delivered"] += e.delivered
    d.update(adult=e.alive.copy(), energy=e.energy.copy())
    return d


def follow(b, mode):
    e = b.env
    d = {k: np.zeros(b.n, np.int32) for k in
         ("probe", "next", "after", "next_alt", "after_alt", "good", "alt_eaten", "intervening")}
    d.update(probe_energy=np.zeros(b.n), after_energy=np.zeros(b.n))
    probe = d["probe"]
    while e.t < END:
        before = e.energy.copy()
        if mode == "reverse":
            # At the first old swallow both loss branches coincide. Thereafter
            # reverse only on islands that have actually encountered that loss.
            e.food[:] = b.original ^ (probe > 0)
            e.food[(probe == 0) & (e.hand == b.original)] ^= 1
            _, held, _ = b.step()
        else:
            _, held, _ = b.step(mode, np.ones(b.n, bool))
        old = e.swallowed & (held == b.original)
        first = old & (probe == 0)
        probe[first] = e.t
        d["probe_energy"][first] = before[first]
        d["good"] += e.good
        d["alt_eaten"] += e.swallowed & ~old
        ready = (probe > 0) & (e.t > probe + 6)
        d["intervening"] += (probe > 0) & ~first & ~ready & e.swallowed
        for key, mask in (("next", probe > 0), ("after", ready)):
            take = mask & e.picked & (d[key] == 0)
            d[key][take] = e.t
            d[key + "_alt"][take] = e.hand[take] != b.original[take]
            if key == "after":
                d["after_energy"][take] = before[take]
    d.update(alive=e.alive.copy(), death=b.death.copy())
    return d


def simulate(seed, n=1024):
    birth = initialize(seed, "half", from_birth=True, n=n).grow(START)
    out = dict(food=birth.original, entered=birth.env.alive, initial_energy=birth.env.energy)
    for name, plan in PLANS.items():
        b = deepcopy(birth)
        growth = develop(b, plan)
        out.update({name + "_" + k: v for k, v in growth.items()})
        for mode in MODES:
            data = follow(deepcopy(b), mode)
            out.update({f"{name}_{mode}_{k}": v for k, v in data.items()})
        print(seed, name, "entered/grown/adult/full/probe/after/changed",
              out["entered"].sum(), growth["grown"].sum(), growth["adult"].sum(),
              (growth["opportunities"] >= 24).sum(),
              *[np.count_nonzero(out[name + "_once_" + k]) for k in ("probe", "after", "after_alt")],
              flush=True)
    return out


def run(seed):
    data = simulate(seed)
    np.savez_compressed(HERE / f"free-{seed}.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.pilot:
        run(PILOT)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, SEEDS))
