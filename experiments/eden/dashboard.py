"""Build the self-contained Eden 001-A figure from the paired trial files."""
import csv
import json
from pathlib import Path

import numpy as np

from run import Trial


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def examples():
    records = []
    for food, name in enumerate(("world0.csv", "world0_mirror.csv")):
        with (RESULTS / name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 512 or any(
            int(r["step"]) != t or int(r["food"]) != food for t, r in enumerate(rows, 1)
        ):
            raise ValueError(f"Unexpected world record in {name}")
        records.append(dict(
            energy=[float(rows[0]["energy_before"])] + [float(r["energy_after"]) for r in rows],
            hand=[int(r["hand"]) for r in rows],
            action=[int(r["action"]) for r in rows],
            gain=[int(r["gain"]) for r in rows],
        ))
    with (RESULTS / "first_bite.csv").open(encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f)
                   if r["model"] == "B" and r["metric"] == "swallow_if_held")
    return dict(records=records, pairs=int(row["observed"]),
                nourished=float(row["nourished"]), inert=float(row["inert"]))


def collect():
    models = ("B", "frozen", "no_trace", "table", "actor", "random", "clock", "A", "C")
    cases = [Trial(m, d, g) for m in models for d in (0, 3, 8) for g in (0, 60, 120)]
    cells = {}
    for trial in cases:
        path = RESULTS / "raw" / trial.key
        with path.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        steps = [int(r["step"]) for r in rows]
        curves = [[int(r[key]) for r in rows] for key in ("live", "fed", "fed_twice")]
        with np.load(path.with_suffix(".npz")) as a:
            if not cells:
                n, seed, times = len(a["survived"]), int(a["seed"]), steps
            if (len(a["survived"]), int(a["seed"]), steps) != (n, seed, times):
                raise ValueError(f"Inconsistent sample or time axis in {path}")
            if steps[-1] != 512 or [line[-1] for line in curves] != [
                np.count_nonzero(a[key]) for key in ("survived", "first_gain", "second_gain")
            ]:
                raise ValueError(f"Endpoint mismatch in {path}")
            first = a["first_gain"]
            cells.setdefault(trial.model, {})[f"{trial.delay}/{trial.grace}"] = {
                "curves": curves,
                "selective": int(a["selective"].sum()),
                "median": float(np.median(first[first > 0])) if first.any() else None,
            }
    return dict(n=n, seed=seed, steps=times, cells=cells, example=examples())


if __name__ == "__main__":
    template = (HERE / "dashboard.txt").read_text(encoding="utf-8")
    data = json.dumps(collect(), separators=(",", ":"), allow_nan=False)
    output = RESULTS / "伊甸园-001A.html"
    output.write_text(template.replace("__TRIAL_DATA__", data), encoding="utf-8")
    print(output)
