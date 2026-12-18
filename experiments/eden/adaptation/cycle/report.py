"""Validate stored individual outcomes and rebuild the paired comparisons."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(d):
    assert len(d["seed"]) == 824
    assert np.all((d["switch"] >= 288) & (d["switch"] <= 351))
    assert np.all(d["horizon"] == d["switch"]+256)
    assert np.all((d["death"] == 0) == d["alive"])
    end = np.where(d["alive"], d["horizon"], d["death"])
    assert np.all(end > 256)
    assert np.all(d["at_risk"] == (end > d["switch"]))
    assert np.all((d["first_good"] > 0) == (d["good"] > 0))
    assert np.all((d["third"] > 0) == (d["good"] >= 3))
    assert np.all(d["good"] <= d["attempts"])
    np.testing.assert_array_equal(d["late_select"], d["alive"] & (d["late"] >= 4)
                                  & (4*d["late"] >= 3*d["late_eaten"]))
    arm = d["arm"][0]
    schedule = arm.split("_")[0]
    windows, seconds, post, finished = (np.zeros(824, int) for _ in range(4))
    for i in range(6):
        start = d[f"start{i}"]
        delta = start-(257+i*64)
        active = start > 0
        assert np.all((~active) | ((delta >= 0) & (delta <= 32) & (start <= end)))
        if schedule in ("fixed", "late"):
            due = 257+i*64 + 32*(schedule == "late")
            np.testing.assert_array_equal(start, np.where(end >= due, due, 0))
        if schedule == "deadline":
            assert np.all(active | (end < 289+i*64))
        windows += active
        seconds += np.where(active, np.minimum(end-start+1, 6), 0)
        post += np.maximum(0, np.minimum(end, start+5)-np.maximum(d["switch"], start-1))
        finished += active & ((start+5 < end) | ((start+5 == end) & d["alive"]))
    if schedule == "fed":
        np.testing.assert_array_equal(d["full_starts"], windows)
        assert np.all((windows == 0) | (d["reached80"] == 1))
    asleep = "awake" not in arm
    np.testing.assert_array_equal(d["windows"], windows)
    np.testing.assert_array_equal(d["seconds"], seconds)
    np.testing.assert_array_equal(d["rests"], windows * asleep)
    np.testing.assert_array_equal(d["rest_seconds"], seconds * asleep)
    np.testing.assert_array_equal(d["slept"], post * asleep)
    np.testing.assert_array_equal(d["cheap_seconds"], seconds * arm.endswith("save"))
    np.testing.assert_array_equal(d["fades"], finished * arm.endswith(("color", "global")))


def summary(d, seed):
    sel = np.ones(len(d["seed"]), bool) if seed == "all" else d["seed"] == seed
    def total(k):
        return int(d[k][sel].sum())
    def count(k):
        return int(np.count_nonzero(d[k][sel]))
    n = int(sel.sum())
    return dict(mode=d["mode"][0], arm=d["arm"][0], seed=seed, n=n, reached80=total("reached80"),
                slept=count("rests"), rests=total("rests"), rest_seconds=total("rest_seconds"),
                mean_seconds=round(total("rest_seconds")/n, 2), post_sleepers=count("slept"),
                post_seconds=total("slept"), sleep_gain=total("sleep_gain"),
                cheap_seconds=total("cheap_seconds"), fades=total("fades"),
                died_before=n-total("at_risk"), alert=count("alert"),
                one=count("first_good"), three=count("third"), alive=total("alive"),
                selective=total("late_select"), good=total("good"), eaten=total("attempts"))


def contrast(groups, mode, arm, reference):
    for field in ("alive", "late_select", "first_good", "third"):
        diff = (groups[mode, arm][field] > 0).astype(int) - (groups[mode, reference][field] > 0)
        mean = diff.mean()*100
        half = 196*diff.std(ddof=1)/np.sqrt(len(diff))
        yield dict(mode=mode, arm=arm, reference=reference, metric=field,
                   won=int((diff > 0).sum()), lost=int((diff < 0).sum()), net=int(diff.sum()),
                   diff_pp=round(mean, 2), lo_pp=round(mean-half, 2), hi_pp=round(mean+half, 2))


def report(data):
    groups, rows, pairs = {}, [], []
    arms = np.unique(data["arm"])
    assert len(arms) == 15
    for mode in ("stable", "reverse"):
        for arm in arms:
            mask = (data["arm"] == arm) & (data["mode"] == mode)
            d = groups[mode, arm] = {k: v[mask] for k, v in data.items()}
            check(d)
            base = groups["stable", arms[0]]
            for key in ("seed", "island", "food", "switch", "prior_e"):
                np.testing.assert_array_equal(d[key], base[key])
            for key in ("pre_energy", "false_early", "at_risk"):
                np.testing.assert_array_equal(d[key], groups["stable", arm][key])
            rows.extend(summary(d, seed) for seed in ("all", 412181, 412182))
        # Gated arms must agree through the first scheduled onset.
        def first(d):
            starts = np.stack([d[f"start{i}"] for i in range(6)])
            return np.min(np.where(starts > 0, starts, np.inf), axis=0)
        for arm in arms:
            if arm.startswith("fed_"):
                np.testing.assert_array_equal(first(groups[mode, arm]), first(groups[mode, "fed_rest"]))
            if arm != "none_awake":
                pairs.extend(contrast(groups, mode, arm, "none_awake"))
        for a, b in [("fed_rest", "fixed_rest"), ("deadline_rest", "fixed_rest"),
                     ("deadline_rest", "late_rest"), ("fed_rest", "deadline_rest")]:
            pairs.extend(contrast(groups, mode, a, b))
        for timing in ("fixed_", "fed_"):
            for a, b in [("save", "rest"), ("global", "rest"), ("color", "rest"),
                         ("color", "awake_color"), ("save", "awake_save")]:
                pairs.extend(contrast(groups, mode, timing+a, timing+b))
    for seed in (412181, 412182):
        old_path = HERE.parents[1] / "movement" / "results" / f"transfer-{seed}.npz"
        with np.load(old_path) as old:
            death = old["10_death"]
            ids = np.flatnonzero((death > 256) | (death == 0))
            mask = base["seed"] == seed
            np.testing.assert_array_equal(ids, base["island"][mask])
            np.testing.assert_array_equal(old["10_food"][ids], base["food"][mask])
    write("summary.csv", rows)
    write("paired.csv", pairs)


if __name__ == "__main__":
    with np.load(HERE / "lives.npz") as data:
        report(dict(data))
