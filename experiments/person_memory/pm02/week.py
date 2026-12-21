"""Paired D45–51 free continuation, one encoding vs daily re-encoding."""
from argparse import ArgumentParser
from copy import deepcopy
import csv
from time import perf_counter

from common import ARMS, DAY, OUT, TEST, TRAIN, Results, cohort, np, write
from contact import decode


def check_first(stats):
    with (OUT / "contact.csv").open(encoding="utf-8") as f:
        prior = {(r["condition"], r["metric"]): float(r["mean"])
                 for r in csv.DictReader(f)
                 if int(r["seed"]) == stats.seed and r["probe"] == "day"}
    checked = 0
    for row in stats.stats:
        if row["seed"] != stats.seed or row["step"] != 45:
            continue
        metric = row["metric"]
        if metric in ("any_diff", "act_diff", "survived"):
            assert row["mean"] == prior[row["condition"], metric]
            checked += 1
    assert checked == 12


def evaluate(p, stats, pilot):
    stats.start(p)
    states = {(fmt, "once"): decode(p, fmt) for fmt in ("fp32", "fp16")}
    ever = {}
    for day in range(45, 52):
        assert p.tick == (day-1)*DAY
        ref = p.run(DAY)[:, :, 5].copy()
        assert p._date == day-1
        for fmt in ("fp32", "fp16"):
            for schedule in ("once", "daily"):
                key = fmt, schedule
                if day == 45 and schedule == "daily":
                    states[key] = deepcopy(states[fmt, "once"])
                    diff = first_diff
                else:
                    if schedule == "daily":
                        states[key] = decode(states[key], fmt)
                    q = states[key]
                    assert q.tick == (day-1)*DAY
                    diff = q.run(DAY)[:, :, 5] != ref
                    assert q._date == p._date
                    np.testing.assert_array_equal(q._random, p._random)
                    if day == 45:
                        first_diff = diff
                changed = diff.any(1)
                ever[key] = ever.get(key, False) | changed
                stats.add(fmt, schedule, day, dict(any_diff=changed, act_diff=diff.mean(1),
                          cumulative=ever[key], survived=states[key].alive))
        if day == 45 and not pilot:
            check_first(stats)
        print(p.seed, day, "done", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    stats = Results()
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        evaluate(cohort(seed, 4 if pilot else 256), stats, pilot)
        print(seed, round(perf_counter()-start, 2), "seconds elapsed", flush=True)
    if not pilot:
        write("week", [dict(row, identities=len(stats.ids), paths=len(ARMS)*len(stats.ids))
                       for row in stats.stats])
