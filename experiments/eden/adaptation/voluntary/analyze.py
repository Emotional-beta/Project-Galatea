"""Audit the window records and summarize the two cohorts independently."""
import argparse
import csv

from voluntary import CASES, END, HERE, LENGTH, PERIOD, ROUNDS, SEEDS, START
import numpy as np

BANDS = ("low", "mid", "full")


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def rate(x):
    return round(float(np.mean(x))*100, 2) if x.size else None


def interval(x):
    avg = x.mean()
    half = 1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(diff_pp=rate(x), low_pp=round((avg-half)*100, 2), high_pp=round((avg+half)*100, 2))


def audit(d, arm):
    rule, pause, cheap = CASES[arm]
    start = START+1+PERIOD*np.arange(ROUNDS)
    end = np.where(d["alive"], END, d["death"])[:, None]
    option = d["option"]
    assert np.all((d["death"] == 0) == d["alive"])
    assert np.all(d["at_risk"] == (end[:, 0] > d["switch"]))
    assert np.all((end >= start) == (option >= 0))
    assert np.all((option >= 0) == (d["energy4"] >= 0))
    assert np.all((end >= start+LENGTH) == (d["feedback4"] != -999))
    duration = (np.clip(end-start+1, 0, LENGTH)*(option == 1)).sum(1)
    np.testing.assert_array_equal(d["cheap_seconds"], duration * cheap)
    np.testing.assert_array_equal(d["sleep_seconds"], duration * pause)
    np.testing.assert_array_equal(d["prior_e"]*4, d["energy4"][:, 0])
    np.testing.assert_array_equal(d["third"] > 0, d["good"] >= 3)
    if rule == "none":
        assert not (option == 1).any()
    # Reconstruct preferences from window records alone.
    for band in range(3):
        mask = np.ones_like(option, bool) if rule == "pool" else bands(d) == band
        if rule in ("pool", "learn", "freeze"):
            first = mask & (mask.cumsum(1) <= 2) & (option >= 0)
            assert np.all((first & (option == 1)).sum(1)[first.sum(1) == 2] == 1)
        for k in (8, 16, 32):
            complete = mask[:, :k] & (d["feedback4"][:, :k] != -999)
            p = np.zeros(len(option), int) if rule == "none" else np.full(len(option), 5)
            if rule in ("pool", "learn"):
                means = []
                for choice in (0, 1):
                    use = complete & (option[:, :k] == choice)
                    means.append((use*d["feedback4"][:, :k]).sum(1)/(1+use.sum(1)))
                ready = complete.sum(1) >= 2
                p[ready] += 3*np.sign(means[1]-means[0])[ready].astype(int)
            np.testing.assert_array_equal(d[f"p{k}"][:, band], p)


def bands(d):
    return np.digitize(d["energy4"], [240, 320])


def summary(d, seed, mode, arm):
    chosen = d["option"] == 1
    gap = (d["p32"][:, 2]-d["p32"][:, 0])/10
    return dict(mode=mode, arm=arm, seed=seed, n=len(gap), alive=int(d["alive"].sum()),
                died_before=int((~d["at_risk"]).sum()), one=int((d["good"] > 0).sum()),
                three=int((d["good"] >= 3).sum()), selective=int(d["late_select"].sum()),
                alerts=int((d["alert"] > 0).sum()), windows=int((d["option"] >= 0).sum()),
                chosen=int(chosen.sum()), sleep_seconds=int(d["sleep_seconds"].sum()),
                cheap_seconds=int(d["cheap_seconds"].sum()),
                low=rate(d["p32"][:, 0]/10), mid=rate(d["p32"][:, 1]/10),
                full=rate(d["p32"][:, 2]/10), **interval(gap))


def exposure(d, mode, arm):
    valid = d["feedback4"] != -999
    chosen = d["option"] == 1
    for b, name in enumerate(BANDS):
        offers = (bands(d) == b) & (d["option"] >= 0)
        after = offers & (offers.cumsum(1) > 2)
        seen = offers.sum(1)
        yield dict(mode=mode, arm=arm, band=name, n=len(seen), ever=int((seen > 0).sum()),
                   pair=int(((offers & valid).sum(1) >= 2).sum()), offers=int(seen.sum()),
                   chosen=int(chosen[offers].sum()), actual_pct=rate(chosen[offers]),
                   after_two=int(after.sum()), after_two_pct=rate(chosen[after]),
                   **{f"p{k}": rate(d[f"p{k}"][:, b]/10) for k in (8, 16, 32)})


def balanced(d, mode, arm):
    # Same people, first two complete windows in each of the two bands.
    scores = []
    both = np.ones(len(d["alive"]), bool)
    for b in (0, 2):
        valid = (bands(d) == b) & (d["feedback4"] != -999)
        pair = valid & (valid.cumsum(1) <= 2)
        both &= pair.sum(1) == 2
        scores.append((pair*(2*d["option"]-1)*d["feedback4"]).sum(1))
    low, high = [0.5+0.3*np.sign(x[both]) for x in scores]
    return dict(mode=mode, arm=arm, n=len(both), both_pairs=int(both.sum()),
                low=rate(low), full=rate(high), **interval(high-low))


def initial(groups):
    # Before any learning or reversal, the three learners have the same random order.
    arms = ("awake", "learn", "cheap_learn", "awake_learn")
    d = groups["stable", "learn"]
    treated = d["option"][:, 0] == 1
    for arm in arms[1:]:
        np.testing.assert_array_equal(groups["stable", arm]["option"][:, 0] == 1, treated)
    scores = np.stack([groups["stable", a]["feedback4"][:, 0] for a in arms])
    for b, name in enumerate(BANDS):
        assigned = treated & (bands(d)[:, 0] == b)
        completed = assigned & (scores != -999).all(0)
        for arm, score in zip(arms, scores):
            yield dict(band=name, arm=arm, assigned=int(assigned.sum()),
                       deaths=int((assigned & (score == -999)).sum()),
                       common=int(completed.sum()), mean_change=round(score[completed].mean()/4, 3))


def report(stage):
    folder = HERE/stage
    with np.load(folder/"lives.npz") as file:
        data = dict(file)
    summaries, opportunities, balanced_rows, pairs = [], [], [], []
    groups = {}
    for mode in ("stable", "reverse"):
        for arm in CASES:
            mask = (data["mode"] == mode) & (data["arm"] == arm)
            d = groups[mode, arm] = {k: v[mask] for k, v in data.items()}
            audit(d, arm)
            np.testing.assert_array_equal(np.unique(d["seed"]), SEEDS[stage])
            for k in ("seed", "island", "prior_e", "food", "switch"):
                np.testing.assert_array_equal(d[k], groups["stable", "awake"][k])
            for k in ("pre_energy", "at_risk"):
                np.testing.assert_array_equal(d[k], groups["stable", arm][k])
            if arm == "coin_awake":
                a, b = d["option"], groups[mode, "coin_sleep"]["option"]
                same = (a >= 0) & (b >= 0)
                np.testing.assert_array_equal(a[same], b[same])
            summaries.append(summary(d, "all", mode, arm))
            for seed in SEEDS[stage]:
                sub = {k: v[d["seed"] == seed] for k, v in d.items()}
                summaries.append(summary(sub, seed, mode, arm))
            opportunities.extend(exposure(d, mode, arm))
            if CASES[arm][0] == "learn":
                balanced_rows.append(balanced(d, mode, arm))
        for arm, reference in (("learn", "frozen"), ("learn", "awake"), ("learn", "pooled"),
                               ("cheap_learn", "cheap_frozen"), ("cheap_learn", "learn"),
                               ("cheap_learn", "awake"), ("cheap_learn", "awake_learn"),
                               ("awake_learn", "awake_frozen"), ("coin_sleep", "coin_awake")):
            for outcome in ("alive", "late_select"):
                diff = groups[mode, arm][outcome].astype(int)-groups[mode, reference][outcome]
                pairs.append(dict(mode=mode, arm=arm, reference=reference, outcome=outcome,
                                  won=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                                  net=int(diff.sum()), **interval(diff)))
    for file, rows in (("summary", summaries), ("exposure", opportunities),
                       ("balanced", balanced_rows), ("paired", pairs), ("initial", list(initial(groups)))):
        write(folder/f"{file}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SEEDS)
    report(parser.parse_args().stage)
