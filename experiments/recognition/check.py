"""Recompute the action-only lower bound and audit the reported scores from CSV."""
from pathlib import Path
import csv
import hashlib
import numpy as np

here = Path(__file__).resolve().parent


def read(name):
    with (here / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


for line in (here / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ")
    assert hashlib.sha256((here.parent / name).read_bytes()).hexdigest() == expected, name

scores = read("scores")
diag = read("diagnostic")
predictions = read("predictions")
assert len({(r["seed"], r["island"], r["arm"]) for r in predictions}) == len(predictions)
for group, size in (("five", 448), ("26606", 96)):
    rows = [r for r in predictions if (r["seed"] == "26606") == (group == "26606")]
    assert len(rows) == 3*size
    for i in range(0, len(rows), 3):
        triple = rows[i:i+3]
        assert len({(r["seed"], r["island"], r["same_week"]) for r in triple}) == 1
        assert [r["arm"] for r in triple] == ["stable", "replay", "change"]

    def field(name):
        return np.array([float(r[name]) for r in rows]).reshape(size, 3)

    y = field("D")
    np.testing.assert_allclose(field("p_plus")-field("p_minus"), y)
    selected = field("same_week")[:, 0].astype(bool)
    lower = np.var(y[selected], axis=1).sum()/size
    print(group, "identical", int(selected.sum()), "MSE floor", lower,
          "RMSE floor (pp)", np.sqrt(lower)*100, "fraction of variance", lower/y.var())
    score, = [r for r in scores if r["group"] == group and r["target"] == "D"]
    for col, key in (("constant", "base"), ("total", "total"), ("split", "split")):
        np.testing.assert_allclose(((field(col)-y)**2).mean(), float(score[key]), rtol=1e-12)
    np.testing.assert_allclose(float(score["total"])-float(score["split"]), float(score["gain"]))
    for r in diag:
        if r["group"] == group and r["target"] == "D":
            np.testing.assert_allclose(float(r["base"]), float(score["base"]))
            assert float(r["max_abs"]) < 1
print("Inputs and main scores verified.")

