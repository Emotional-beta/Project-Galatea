"""004-C paired percentage-point contrasts and original-pair cluster bootstrap."""
import numpy as np


PRIMARY = [
    ("new-new_none", "direct"),
    ("new-new_none", "bout"),
    ("new-new_none-reverse+reverse_none", "direct"),
]
SECONDARY = []
for contrast in (
    "linked-old_none", "new-new_none", "new-new_none-linked+old_none",
    "panel-linked", "trees-linked", "new-linked", "new-panel", "new-trees",
    "reverse-reverse_none", "reverse-new", "reverse_none-new_none",
    "new_own-new_none", "new_seen-new_none", "new-new_seen", "new-new_own",
    "reverse_own-reverse_none", "reverse_seen-reverse_none",
    "reverse-reverse_seen", "reverse-reverse_own",
):
    for metric in ("offer", "tried", "complete", "direct", "bout", "ever",
                   "fresh", "again", "week1", "week2"):
        if (contrast, metric) not in PRIMARY:
            SECONDARY.append((contrast, metric))


def _paired(rows):
    by_id = {}
    for row in rows:
        condition = row["condition"]
        if condition in ("short", "split"):
            continue
        key = row["seed"], row["arm"], row["id"]
        pair = by_id.setdefault(key, {})
        if condition in pair:
            raise ValueError(f"duplicate {condition} for {key}")
        pair[condition] = row
    return [by_id[key] for key in sorted(by_id)]


def _intervals(sample, tests, rng):
    if not sample:
        return [dict(contrast=c, metric=m, n=0, clusters=0, diff="", lo="", hi="")
                for c, m in tests]
    _, ix, counts = np.unique([p["new"]["cluster"] for p in sample],
                              return_inverse=True, return_counts=True)
    k = len(counts)
    # A cluster draw applies jointly to every branch and endpoint in this sample.
    draw = rng.integers(k, size=(5000, k))
    weights = np.zeros((5000, k))
    np.add.at(weights, (np.arange(5000)[:, None], draw), 1)
    denominator = (weights @ counts)[:, None]
    sums = np.zeros((k, len(tests)))
    for j, (contrast, metric) in enumerate(tests):
        for term in contrast.replace("-", "+-").split("+"):
            branch = term.lstrip("-")
            values = [p[branch][metric] for p in sample]
            sign = -1 if term.startswith("-") else 1
            sums[:, j] += sign * np.bincount(ix, weights=values)
    diff = 100 * sums.sum(0) / len(sample)
    lo, hi = np.quantile(100 * (weights @ sums) / denominator, [.025, .975], axis=0)
    return [dict(contrast=c, metric=m, n=len(sample), clusters=k,
                 diff=diff[j], lo=lo[j], hi=hi[j]) for j, (c, m) in enumerate(tests)]


def _gate(group, offered, eligible, tests):
    completed = [p["new"] for p in eligible if p["new"]["complete"]]
    offer_clusters = len({p["new"]["cluster"] for p in offered})
    complete_clusters = len({r["cluster"] for r in completed})
    enough = min(len(offered), len(completed)) >= 48 and min(offer_clusters, complete_clusters) >= 12
    order = {m: sum(r[m] for r in completed) for m in ("old_order", "opposite", "same")}
    direction = order["old_order"] > order["opposite"]
    lower = [t["lo"] for t in tests]
    passed = enough and direction and min(lower) > 0
    return dict(group=group, offer=len(offered), offer_clusters=offer_clusters,
                complete=len(completed), complete_clusters=complete_clusters, **order,
                direct_lo=lower[0], bout_lo=lower[1], interaction_lo=lower[2],
                enough=int(enough), direction=int(direction), passed=int(passed))


def stats(rows, out, csvout):
    pairs = _paired(rows)
    rng = np.random.default_rng(404101)
    contrasts, gates = [], []
    groups = ("initial", "replication", "pooled")
    samples = {}
    for group in groups:
        full = [p for p in pairs if group == "pooled" or p["linked"]["group"] == group]
        eligible = [p for p in full if p["linked"]["eligible"]]
        offered = [p for p in eligible if all(p[c]["offer"] for c in
                   ("new", "new_none", "reverse", "reverse_none"))]
        samples[group] = dict(eligible=eligible, all=full, offer=offered)

    def add(group, population, rule, tests):
        sample = samples[group][population]
        if rule != "all":
            sample = [p for p in sample if p["linked"]["rule"] == rule]
        result = _intervals(sample, tests, rng)
        contrasts.extend(dict(group=group, population=population, rule=rule, **r) for r in result)
        return result

    # Keep both decision samples first, independent of supplementary analyses.
    for group in ("initial", "replication"):
        result = add(group, "eligible", "all", PRIMARY)
        gates.append(_gate(group, samples[group]["offer"], samples[group]["eligible"], result))
    for gate in gates:
        gate["supported"] = int(all(g["passed"] for g in gates))
    for group in groups:
        for population in samples[group]:
            if population != "eligible" or group == "pooled":
                add(group, population, "all", PRIMARY)
            for rule in (0, 1):
                add(group, population, rule, PRIMARY)
    for group in groups:
        for population in ("eligible", "all"):
            add(group, population, "all", SECONDARY)
    csvout(out / "contrasts.csv", contrasts)
    csvout(out / "gates.csv", gates)
