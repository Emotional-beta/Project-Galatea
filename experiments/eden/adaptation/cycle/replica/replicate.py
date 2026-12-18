"""Follow-up on new islands. Primary endpoint: fed_rest vs none_awake survival after reversal."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_cycle import Cycles, START
from report import contrast, summary
import numpy as np

SEEDS = (613301, 613302, 613303, 613304)
ARMS = ("none_awake", "fed_rest", "fixed_rest", "deadline_rest")


def run():
    branches = []
    for seed in SEEDS:
        cohort = Cycles(seed).grow(START)
        dates = np.random.default_rng([seed, 1001]).integers(288, 352, cohort.n)
        for mode in ("stable", "reverse"):
            for arm in ARMS:
                d = deepcopy(cohort).follow(*arm.split("_"), mode, dates)
                np.testing.assert_array_equal(d["island"], np.flatnonzero(cohort.env.alive))
                print(seed, mode, arm, len(d["island"]), d["alive"].sum(), flush=True)
                branches.append(d)
    data = {k: np.concatenate([d[k] for d in branches]) for k in branches[0]}
    np.savez_compressed(HERE / "lives.npz", **data)


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(data):
    groups, rows, pairs = {}, [], []
    for mode in ("stable", "reverse"):
        for arm in ARMS:
            mask = (data["arm"] == arm) & (data["mode"] == mode)
            d = groups[mode, arm] = {k: v[mask] for k, v in data.items()}
            base = groups["stable", "none_awake"]
            for key in ("seed", "island", "food", "switch", "prior_e"):
                np.testing.assert_array_equal(d[key], base[key])
            for key in ("pre_energy", "at_risk", "false_early"):
                np.testing.assert_array_equal(d[key], groups["stable", arm][key])
            np.testing.assert_array_equal(np.unique(d["seed"]), SEEDS)
            assert len(np.unique(d["seed"]*1024+d["island"])) == len(d["seed"])
            assert np.all((d["switch"] >= 288) & (d["switch"] <= 351))
            assert np.all(d["horizon"] == d["switch"]+256)
            assert np.all((d["death"] == 0) == d["alive"])
            assert np.all((d["first_good"] > 0) == (d["good"] > 0))
            assert np.all((d["third"] > 0) == (d["good"] >= 3))
            end = np.where(d["alive"], d["horizon"], d["death"])
            assert np.all(end > START)
            assert np.all(d["at_risk"] == (end > d["switch"]))
            starts = np.stack([d[f"start{i}"] for i in range(6)])
            due = 257+64*np.arange(6)[:, None]
            active = starts > 0
            assert np.all(~active | ((starts >= due) & (starts <= due+32) & (starts <= end)))
            assert np.all(d["rests"] == active.sum(0))
            assert np.all(d["rest_seconds"] == np.where(active, np.minimum(6, end-starts+1), 0).sum(0))
            if arm == "fixed_rest":
                np.testing.assert_array_equal(starts, np.where(end >= due, due, 0))
            if arm == "deadline_rest":
                assert np.all(active | (end < due+32))
            if arm == "fed_rest":
                np.testing.assert_array_equal(d["full_starts"], d["rests"])
            if arm == "none_awake":
                assert not active.any()
            rows.extend(summary(d, seed) for seed in ("all", *SEEDS))
        for a, b in (("fed_rest", "none_awake"), ("fixed_rest", "none_awake"),
                     ("deadline_rest", "none_awake"), ("fed_rest", "fixed_rest"),
                     ("fed_rest", "deadline_rest"), ("deadline_rest", "fixed_rest")):
            pairs.extend(contrast(groups, mode, a, b))
    write("summary.csv", rows)
    write("paired.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if not parser.parse_args().check:
        run()
    with np.load(HERE / "lives.npz") as stored:
        report(dict(stored))
