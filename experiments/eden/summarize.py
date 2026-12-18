"""Validate individual outcomes, write tidy CSVs, and package the paired data."""
import csv
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from run import Trial, save_csv, trials


ROOT = Path("results")
SUITES = ("main", "growth", "pretrain", "transfer", "sensing", "replication", "mechanism", "timing", "short")


def wilson(k, n):
    z = 1.959964
    p = k / n
    center = p + z*z / (2*n)
    radius = z * np.sqrt((p*(1-p) + z*z/(4*n)) / n)
    scale = 1 + z*z/n
    return max(0., (center-radius)/scale), min(1., (center+radius)/scale)


def check(path, t, d):
    n = len(d["food"])
    death = d["death"]
    assert np.array_equal(d["survived"], death == 0)
    end = np.where(death, death, t.horizon)
    seen = d["first_gain"] > 0
    good = d["first_good"]
    delay = np.where(good <= t.fast, 0, t.delay)
    assert np.all(seen <= ((good > 0) & (good + delay - t.jitter <= end)))
    assert np.all(((good > 0) & (good + delay + t.jitter <= end)) <= seen)
    assert np.all(abs((d["first_gain"] - good - delay)[seen]) <= t.jitter)
    assert np.array_equal(d["second_gain"] > 0, d["gains"] >= 2)
    assert (d["late_good"] <= d["late_eats"]).all()
    assert np.array_equal(d["late_steps"], np.maximum(0, end - (t.horizon-128)))
    assert np.array_equal(d["selective"], (death == 0) & (d["late_good"] >= 8)
                          & (4*d["late_good"] >= 3*d["late_eats"]))
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = int(row["step"])
            assert int(row["live"]) == n - ((death > 0) & (death <= k)).sum()
            for column, field in [("fed", "first_gain"), ("fed_twice", "second_gain")]:
                assert int(row[column]) == ((d[field] > 0) & (d[field] <= k)).sum()
        assert k == t.horizon


def summarize(t, suite, d):
    alive = d["survived"]
    n = len(alive)
    k = int(alive.sum())
    low, high = wilson(k, n)
    earned = d["first_gain"]
    late = alive & (d["late_eats"] > 0)
    select = d["selective"]
    row = dict(suite=suite, seed=int(d["seed"]), **asdict(t), n=n, survived=k,
               rate=k/n, ci_low=low, ci_high=high, selective=int(select.sum()),
               first_swallow=int((d["first_swallow"] > 0).sum()),
               first_gain=int((earned > 0).sum()),
               first_gain_median=np.median(earned[earned > 0]) if earned.any() else "",
               second_gain=int((d["second_gain"] > 0).sum()),
               mean_observed_steps=np.where(alive, t.horizon, d["death"]).mean(),
               mean_late_fraction=(d["late_good"][late]/d["late_eats"][late]).mean() if late.any() else "",
               mean_late_deviation=d["late_deviation"][alive].mean()/128 if k else "")
    for m in (0, 1):
        subset = d["food"] == m
        row[f"n_map{m}"] = int(subset.sum())
        row[f"selective_map{m}"] = int((select & subset).sum())
    for ts in [0, 59, 119, 255, t.horizon-1]:
        for name in ("pref", "gulp"):
            v = d.get(f"{name}_{ts}")
            row[f"{name}_{'last' if ts == t.horizon-1 else ts}"] = (
                np.nanmean(v) if v is not None and np.isfinite(v).any() else "")
    return {key: round(float(v), 7) if isinstance(v, (float, np.floating)) else v for key, v in row.items()}


def contrast(cells, a, b, cohort, outcome, rng):
    # Resampling world IDs is equivalent to resampling the three paired outcomes.
    diff = cells[a][outcome].astype(int) - cells[b][outcome].astype(int)
    n = len(diff)
    counts = np.bincount(diff + 1, minlength=3)
    sample = rng.multinomial(n, counts/n, size=20000)
    low, high = np.quantile((sample[:, 2] - sample[:, 0]) / n, [0.025, 0.975])
    return dict(cohort=cohort, outcome=outcome, left=a.key, right=b.key,
                n=n, left_only=counts[2], right_only=counts[0],
                difference=diff.mean(), low=low, high=high)


def reversal(cohort, model, before, after):
    """Keep the entire originally selective subgroup in the denominator."""
    chosen = ((after["death"] == 0) | (after["death"] > 256)) & (after["early_good"] >= 8)
    chosen &= 4 * after["early_good"] >= 3 * after["early_eats"]
    # New food in the switched condition is the inert item in the unchanged one.
    other = before["late_eats"] - before["late_good"]
    placebo = before["survived"] & (other >= 8) & (4*other >= 3*before["late_eats"])
    return dict(cohort=cohort, model=model, initially_selective=int(chosen.sum()),
                switched_and_alive=int((chosen & after["selective"]).sum()),
                alive_after_switch=int((chosen & after["survived"]).sum()),
                unchanged_chose_other=int((chosen & placebo).sum()),
                unchanged_still_selective=int((chosen & before["selective"]).sum()))


def analyze():
    cells = {"raw": {}, "replica": {}}
    rows, comparisons, reversals = [], [], []
    rng = np.random.default_rng(9286)
    with ZipFile(ROOT / "lives.zip", "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for suite in SUITES:
            cohort = "replica" if suite == "replication" else "raw"
            for t in trials(suite):
                assert t not in cells[cohort]
                stem = ROOT / cohort / t.key
                curve, life = stem.with_suffix(".csv"), stem.with_suffix(".npz")
                with np.load(life) as files:
                    d = dict(files)
                if cells[cohort]:
                    base = next(iter(cells[cohort].values()))
                    assert int(d["seed"]) == int(base["seed"])
                    assert np.array_equal(d["food"], 1 - base["food"] if t.mirror else base["food"])
                check(curve, t, d)
                cells[cohort][t] = d
                rows.append(summarize(t, suite, d))
                for path in (life, curve):
                    archive.write(path, path.relative_to(ROOT))
    for cohort, group in cells.items():
        pairs = []
        for delay in (0, 3, 8):
            for g in (0, 60, 120):
                b = Trial("B", delay, g)
                for m in ("frozen", "no_trace", "table"):
                    pairs.append((b, Trial(m, delay, g)))
            for g in (60, 120):
                pairs.append((Trial("B", delay, g), Trial("B", delay, 0)))
        pairs.extend([(Trial("B", 8, fast=120), Trial("B", 8)),
                      (Trial("B", 3, 120, flip=256), Trial("B", 3, 120))])
        for a, b in pairs:
            if a in group and b in group:
                for outcome in ("survived", "selective"):
                    comparisons.append(contrast(group, a, b, cohort, outcome, rng))
        for model in ("B", "table", "A", "C", "clock"):
            changed = Trial(model, 3, 120, flip=256)
            if changed in group:
                before = group[Trial(model, 3, 120)]
                after = group[changed]
                for field in ("early_eats", "early_good"):
                    np.testing.assert_array_equal(before[field], after[field])
                reversals.append(reversal(cohort, model, before, after))
    save_csv(ROOT / "summary.csv", rows)
    save_csv(ROOT / "effects.csv", comparisons)
    save_csv(ROOT / "reversal.csv", reversals)
    print(f"Verified {len(rows)} cells, {sum(x['n'] for x in rows):,} paired-condition lives")


if __name__ == "__main__":
    analyze()
