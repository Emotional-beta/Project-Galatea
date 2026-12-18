"""Paired follow-up of J endpoints and short tests on detached copies."""
import csv
from copy import deepcopy
from time import perf_counter

from life import ARMS, Life, N, Path, np

OUT = Path(__file__).resolve().parent / "results"
SAMPLE = np.random.default_rng(7001).choice(N, 256, replace=False)


def assay(p):
    # All conditions share a stream independent from the natural trajectory.
    ref = deepcopy(p.yard)
    ref.pos[:] = 12
    ref.obj[:] = [-1, 1]
    draw = np.stack([np.random.default_rng([7002, p.seed, int(i)]).random((120, 3))
                     for i in p.ids], axis=1)
    actions = {}
    for condition in ("same", "item", "position", "color", "background"):
        y = deepcopy(ref)
        if condition == "item":
            y.obj[:] = [1, -1]
        elif condition == "position":
            y.pos[:] = 11
        elif condition == "color":
            y.bin[:] = y.bin[:, ::-1].copy()
        elif condition == "background":
            y.obj[:, 1] = 3
        actions[condition] = np.stack([y.step(d)[:, 5] for d in draw], axis=1)
    same = actions.pop("same")
    release = same == 4
    before = np.arange(120) <= np.where(release.any(1), release.argmax(1), 119)[:, None]
    return {k: ((v != same) & before).any(1) for k, v in actions.items()}


def study(seed, ids, arm, model):
    name = f"{model}-{arm}-{seed}"
    p = Life(seed, arm, ids, model)
    log, tests, times = [], {}, []
    for minute in (960, 970, 1200, 1440):
        start = perf_counter()
        log.append(p.run(minute * 60 - p.seconds))
        times.append(perf_counter() - start)
        if minute == 960:
            before = deepcopy(p.yard)
        if minute == 970:
            for key in ("m", "u", "v", "hist", "pos", "obj", "bin", "memory"):
                if hasattr(before, key):
                    np.testing.assert_array_equal(getattr(before, key), getattr(p.yard, key))
        tests[minute] = assay(p)
    p.save(OUT / f"{name}.npz")
    trace = np.concatenate(log, axis=1)
    np.savez_compressed(OUT / f"log-{name}.npz", ids=ids, trace=trace,
                        **{f"{key}_{t}": x for t, d in tests.items() for key, x in d.items()})
    assert (p.yard.at == 96000).all() and (p.yard.diet == 5).all() and (p.yard.energy == 36).all()
    rows = []
    for minute, result in tests.items():
        if minute == 970:
            for key, value in result.items():
                np.testing.assert_array_equal(tests[960][key], value)
        if model == "K0":
            assert not result["item"].any()
        rate, n, z = result["item"].mean(), len(ids), 1.96
        center = (rate + z*z/(2*n)) / (1 + z*z/n)
        half = z * np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
        rows.append(dict(seed=seed, arm=arm, model=model, minute=minute, n=n,
                         **{k: v.sum() for k, v in result.items()},
                         repeated=(result["item"] & tests[970]["item"]).sum(),
                         lower=round(100*(center-half), 3), upper=round(100*(center+half), 3),
                         cpu_wall_12h=round(sum(times), 4)))
    print(name, rows[1], flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed, ids in [(12301, [609]), (12908, SAMPLE)]:
        for arm in ARMS:
            for model in ("K0", "K1"):
                rows.extend(study(seed, ids, arm, model))
    with (OUT / "assay.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
