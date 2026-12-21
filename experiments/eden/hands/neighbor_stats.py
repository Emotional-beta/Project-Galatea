"""004-D history-weighted Brier errors and paired neighborhood bootstrap."""
from collections import defaultdict

import numpy as np


MODELS = ("actual", "swap", "mean", "merged", "last_any", "last", "scene",
          "count", "book", "exact", "net", "blind", "own")
PRIMARY = ("swap", "mean", "merged")
TASKS = ("fruit", "move")
GROUPS = ("initial", "replication", "pooled")
MIRRORS = ("mirror_x", "mirror_y")


def _table(sample, labels):
    _, index, counts = np.unique([r["cluster"] for r in sample],
                                 return_inverse=True, return_counts=True)
    k = len(counts)
    base = dict(**labels, n=len(sample), births=len({(r["seed"], r["id"]) for r in sample}),
                clusters=k, n0=sum(r["n0"] for r in sample), n1=sum(r["n1"] for r in sample))
    if not sample:
        return dict(**base, **dict.fromkeys(MODELS, "")), [
            dict(**base, control=m, diff="", lo="", hi="") for m in MODELS[1:]]

    errors = np.array([[r[m] for m in MODELS] for r in sample], dtype=float)
    summary = dict(**base, **dict(zip(MODELS, errors.mean(axis=0))))
    paired = errors[:, 1:] - errors[:, :1]
    sums = np.zeros((k, paired.shape[1]))
    np.add.at(sums, index, paired)

    # Reuse the same draws across controls and tables with identical clusters.
    # Each draw counts every qualifying history in the selected neighborhoods.
    rng = np.random.default_rng(404202)
    draws = rng.integers(k, size=(5000, k))
    draws += k * np.arange(5000)[:, None]
    weights = np.bincount(draws.ravel(), minlength=draws.size).reshape(draws.shape)
    boot = (weights @ sums) / (weights @ counts)[:, None]
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    diff = paired.mean(axis=0)
    return summary, [dict(**base, control=m, diff=diff[j], lo=lo[j], hi=hi[j])
                     for j, m in enumerate(MODELS[1:])]


def _gates(contrasts):
    main = {(r["task"], r["group"], r["layout"], r["control"]): r
            for r in contrasts if r["variant"] == "main" and r["subgroup"] == "all"}
    gates = []
    for task in TASKS:
        batches = []
        for group in GROUPS:
            row = main[task, group, "both", "swap"]
            gate = dict(task=task, group=group, n=row["n"], clusters=row["clusters"])
            if group == "pooled":
                for flag in ("enough", "positive_lower", "direction", "passed"):
                    gate[flag] = int(all(b[flag] for b in batches))
            else:
                lower = [main[task, group, "both", c]["lo"] for c in PRIMARY]
                points = [main[task, group, layout, c]["diff"]
                          for layout in MIRRORS for c in PRIMARY]
                enough = row["n"] >= 48 and row["clusters"] >= 12
                positive = all(x != "" and x > 0 for x in lower)
                direction = all(x != "" and x > 0 for x in points)
                gate.update(enough=int(enough), positive_lower=int(positive),
                            direction=int(direction), passed=int(enough and positive and direction))
                batches.append(gate)
            gates.append(gate)
    return gates


def summarize(rows):
    """Tabulate complete history estimates, including zero-coverage primary cells."""
    samples = defaultdict(list)
    cells = {(task, "main", layout) for task in TASKS for layout in ("both", *MIRRORS)}
    for row in rows:
        cell = row["task"], row["variant"], row["layout"]
        cells.add(cell)
        for group in (row["group"], "pooled"):
            samples[cell, group].append(row)

    summary, contrasts = [], []
    for cell in sorted(cells):
        task, variant, layout = cell
        for group in GROUPS:
            full = samples[cell, group]
            subsets = {"all": full}
            if variant == "main" and layout == "both":
                for name, levels in (("collision", (0, 1)), ("diet", ("same", "different", "tie"))):
                    for level in levels:
                        subsets[f"{name}_{level}"] = [r for r in full if r[name] == level]
            for subgroup, sample in subsets.items():
                labels = dict(task=task, variant=variant, layout=layout, group=group,
                              subgroup=subgroup)
                result, tests = _table(sample, labels)
                summary.append(result)
                contrasts.extend(tests)
    return summary, contrasts, _gates(contrasts)
