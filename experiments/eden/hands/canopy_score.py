"""004-G. Offline scoring of frozen choices, paired by history and clustered by neighborhood."""
from canopy_base import (BEGIN, BLOCKS, CYCLE, JOBS, OUT, SITES, SPAN, csvout, eq,
                         folder, np, roster, run_jobs, save, token)
from canopy_choice import LIVE, OCCLUDED, NOW, FLAT
from visit_health import measure
from visit_stats import denominator


BRANCHES = ("linked", "separate", "screen")
STAGES = dict(early=(0, 1), late=(2, 3), all=tuple(range(BLOCKS)),
              **{f"p{b+1}": (b,) for b in range(BLOCKS)})
HEALTH = ("cost", "deficit", "pressure", "low", "meals", "rich", "basket")
LOWER = ("cost", "deficit", "pressure", "low")
OPTIONS = dict(blind=OCCLUDED, now=NOW, flat=FLAT)


def arrivals(actor, mark, i, j):
    """Most recent visible step onto a site, inclusive, within the current cycle."""
    moved = np.zeros_like(actor, bool)
    moved[:, 1:] = (actor[:, :-1] >= 0) & (actor[:, 1:] != actor[:, :-1])
    moved[:, ::CYCLE] = False
    hit = moved & np.isin(actor, SITES)
    indices = np.where(hit, np.arange(actor.shape[1]), -1).reshape(-1, CYCLE)
    last = np.maximum.accumulate(indices, axis=1).reshape(actor.shape)[i, j]
    landing = np.where(last >= 0, actor[i, last], -1)
    texture = np.where(last >= 0, mark[i, last], -1)
    eq(texture >= 0, last >= 0)
    return last, landing, texture


def opportunities(z, ids, b):
    i, j = np.nonzero(z["first"] & z["awake"] & z["dark"][:, None])
    eq(np.flatnonzero(z["dark"]), ids)
    last, landing, texture = arrivals(z["actor"], z["mark"], i, j)
    fields = {k: z[k][i, j] for k in ("actor", "mark", "truth", "partner", "prob",
                                      "blind", "now", "opts")}
    partner = fields["partner"]
    assert ((partner >= 0) & (partner < len(z["fertile"]))).all()
    fertile = z["fertile"][i]
    opposite = fertile ^ z["fertile"][partner] ^ z["mirror"][i]
    start = BEGIN + b*SPAN
    return dict(fields, id=i, tick=start+j, block=np.full(len(i), b, "i1"),
                landed_at=np.where(last >= 0, start+last, -1), landing=landing,
                texture=texture, fertile=fertile, opposite=opposite.astype(bool))


def probe(data):
    """Fit each person's Beta(4,4) cells on the first half, freeze for the second."""
    train = data["block"] < 2
    out = np.where(train, np.nan, .5)
    seen = data["landing"] >= 0
    if seen.any():
        keys = np.column_stack([data[k][seen] for k in ("id", "texture", "landing")])
        _, cell = np.unique(keys, axis=0, return_inverse=True)
        fit = train[seen]
        counts = np.bincount(cell, weights=fit)
        yes = np.bincount(cell, weights=fit*data["truth"][seen])
        out[seen & ~train] = ((4+yes)/(8+counts))[cell[~fit]]
    return out


def utility(choices, truth, fertile):
    rich_side = (truth ^ fertile)[:, None]
    return np.where(choices == rich_side, 1, np.where(choices == 1-rich_side, -1, 0))


def read_block(root, name, ids, b):
    with np.load(root/"light"/name) as f:
        eq(f["ids"][ids], ids)
        assert int(f["begin"]) == BEGIN+b*SPAN
        z = {k: f[k] for k in ("first", "awake", "dark", "actor", "mark", "partner",
                               "prob", "blind", "now", "opts", "truth", "fertile", "mirror")}
    events = opportunities(z, ids, b)
    fertile = z["fertile"][ids]
    del z
    with np.load(root/"raw"/name) as f:
        eq(f["ids"][ids], ids)
        assert int(f["begin"]) == BEGIN+b*SPAN
        raw = dict(begin=f["begin"], **{k: f[k][ids] for k in ("trace", "op", "phase", "drop", "eat")})
    n = np.searchsorted(ids, events["id"])
    j = events["tick"]-int(raw["begin"])
    events["endpos"] = raw["trace"][n, j, 0].astype("i1")
    body = measure(raw, range(len(ids)))
    rich = (raw["trace"][:, :, 5] == 11+fertile[:, None]).sum(1)
    values = {k: np.array([row["all_"+k] for row in body]) for k in HEALTH if k != "rich"}
    return events, dict(values, rich=rich)


def metrics(data, ids, blocks):
    """Pool occasions within a stage before giving each person one vote."""
    keep = np.isin(data["block"], blocks)
    d = {k: v[keep] for k, v in data.items()}
    i = d["id"]
    n = int(ids.max())+1

    def total(x):
        return np.bincount(i, weights=x, minlength=n)[ids]

    counts = dict(cycles=np.full(len(ids), len(blocks)*(SPAN//CYCLE)))
    means = {}
    landing = d["landing"] >= 0
    all_rows = np.ones(len(i), bool)
    flags = dict(opportunities=all_rows, visible=d["actor"] >= 0, landings=landing)
    choices = d["opts"]
    score = utility(choices, d["truth"], d["fertile"])
    live = score[:, LIVE]
    flags.update(rich_side=live > 0, poor_side=live < 0, stayed=live == 0)
    # A free activity can also finish at a tree. Keep physical arrivals separate.
    arrived = np.isin(d["endpos"], SITES)
    rich = d["endpos"] == SITES[d["truth"] ^ d["fertile"]]
    flags.update(arrived=arrived, arrived_rich=rich, arrived_poor=arrived & ~rich,
                 free_arrival=arrived & (live == 0))
    for key, col in OPTIONS.items():
        flags[key+"_changed"] = choices[:, LIVE] != choices[:, col]
        flags[key+"_reversed"] = live*score[:, col] == -1
        flags[key+"_win"] = live > score[:, col]
        flags[key+"_loss"] = live < score[:, col]
    for label, mask in (("", all_rows), ("landing_", landing),
                        ("same_", ~d["opposite"]), ("opposite_", d["opposite"])):
        if label:
            flags[label+"opportunities"] = mask
            for field in ("changed", "win", "loss"):
                flags[label+"blind_"+field] = mask & flags["blind_"+field]
        denom = np.maximum(total(mask), 1)

        def avg(x):
            return total(x*mask)/denom

        means[label+"action"] = avg(live)
        means[label+"blind_action"] = avg(score[:, OCCLUDED])
        if label in ("same_", "opposite_"):
            continue
        means[label+"flat_action"] = avg(score[:, FLAT])
        means[label+"now_action"] = avg(score[:, NOW])
        means[label+"chance"] = avg(np.full(len(i), .25))
        for k in ("prob", "blind", "now", "probe"):
            key = label+("network" if k == "prob" else k)
            if k == "probe" and min(blocks) < 2:
                means[key] = np.full(len(ids), "")
            else:
                means[key] = avg((d[k].astype(float)-d["truth"])**2)
    counts.update({k: total(v).astype(int) for k, v in flags.items()})
    return counts, means


def choice_file(c, job):
    return OUT/"choices"/c/token(*job)


def batch(job):
    records = sorted((r for r in roster() if r["dark"] and (r["seed"], r["arm"]) == job),
                     key=lambda r: r["id"])
    ids = np.array([r["id"] for r in records])
    assert len(ids) == 64
    rows = {stage: [dict(r, stage=stage) for r in records] for stage in STAGES}
    for c in BRANCHES:
        parts, body = zip(*(read_block(folder(c, b), token(*job), ids, b) for b in range(BLOCKS)))
        data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        data["probe"] = probe(data)
        save(choice_file(c, job), **data)
        for stage, blocks in STAGES.items():
            counts, means = metrics(data, ids, blocks)
            for k in HEALTH:
                combine = np.mean if k in ("cost", "deficit", "pressure") else np.sum
                means[k] = combine([body[b][k] for b in blocks], axis=0)
            for j, r in enumerate(rows[stage]):
                r.update({c+"_"+k: v[j].item() for k, v in {**counts, **means}.items()})
    return [r for part in rows.values() for r in part], tuple(counts)


def bootstrap(rows, values, seed=404512):
    """A draw keeps all arms and both shaded neighbors in an original cluster."""
    _, ix, n = np.unique([r["cluster"] for r in rows], return_inverse=True, return_counts=True)
    totals = np.zeros((len(n), values.shape[1]))
    np.add.at(totals, ix, values)
    draws = np.random.default_rng(seed).integers(len(n), size=(5000, len(n)))
    counts = np.bincount((draws+len(n)*np.arange(len(draws))[:, None]).ravel(),
                         minlength=draws.size).reshape(draws.shape)
    dist = (counts @ totals)/(counts @ n)[:, None]
    bounds = np.quantile(dist, [.025, .975], axis=0)
    return list(zip(values.mean(0), bounds[0], bounds[1]))


def contrasts(stage):
    """Metric, control label, control column, sign for linked minus control."""
    for prefix in ("", "landing_"):
        if min(STAGES[stage]) >= 2:
            yield prefix+"probe", "chance", "linked_"+prefix+"chance", -1
            yield prefix+"probe", "separate", "separate_"+prefix+"probe", -1
        for k in ("chance", "blind", "now"):
            yield prefix+"network", k, "linked_"+prefix+k, -1
        yield prefix+"network", "separate", "separate_"+prefix+"network", -1
        for k in OPTIONS:
            yield prefix+"action", k, "linked_"+prefix+k+"_action", 1
    for prefix in ("same_", "opposite_"):
        yield prefix+"action", "blind", "linked_"+prefix+"blind_action", 1
    for c in ("separate", "screen"):
        yield "action", c, c+"_action", 1
        for k in HEALTH:
            yield k, c, c+"_"+k, -1 if k in LOWER else 1


def paired(rows, labels):
    specs = list(contrasts(labels["stage"]))
    live = np.array([[r["linked_"+s[0]] for s in specs] for r in rows], float)
    control = np.array([[r[s[2]] for s in specs] for r in rows], float)
    changes = (live-control)*np.array([s[3] for s in specs])
    for j, (diff, lo, hi) in enumerate(bootstrap(rows, changes)):
        metric, comparison, _, _ = specs[j]
        v = changes[:, j]
        yield dict(labels, metric=metric, comparison=comparison,
                   live=live[:, j].mean(), control=control[:, j].mean(), diff=diff, lo=lo, hi=hi,
                   positive=int((v > 0).sum()), equal=int((v == 0).sum()), negative=int((v < 0).sum()))


def totals(rows, labels, keys):
    for c in BRANCHES:
        for k in keys:
            field = c+"_"+k
            met = [r for r in rows if r[field]]
            yield dict(labels, condition=c, metric=k, count=sum(r[field] for r in met),
                       people=len(met), neighborhoods=denominator(met)["clusters"])


def decision(counts, effects):
    linked = {r["metric"]: r for r in counts if r["condition"] == "linked"}
    lower = {(r["metric"], r["comparison"]): r["lo"] for r in effects}

    def enough(k):
        return linked[k]["people"] >= 48 and linked[k]["neighborhoods"] >= 12

    def improves(k, *others):
        return all(lower[k, c] > 0 for c in others)

    ok = enough("opportunities")
    return dict(opportunity=ok, landing=enough("landings"),
                probe=ok and enough("landings") and improves("probe", "chance", "separate"),
                network=ok and improves("network", "chance", "blind", "separate"),
                action=ok and linked["blind_changed"]["neighborhoods"] >= 12 and
                       improves("action", "blind", "flat", "separate", "screen"),
                body=improves("cost", "separate", "screen"))


def summarize(rows, keys):
    counts, effects, gates = [], [], []
    for group in ("initial", "replication", "pooled"):
        sample = [r for r in rows if group == "pooled" or r["group"] == group]
        for stage in STAGES:
            part = [r for r in sample if r["stage"] == stage]
            labels = dict(group=group, stage=stage, **denominator(part))
            raw = list(totals(part, labels, keys))
            contrasts_here = list(paired(part, labels))
            counts.extend(raw)
            effects.extend(contrasts_here)
            if stage == "late":
                flags = decision(raw, contrasts_here)
                if group == "pooled":
                    flags = {k: all(batch[k] for batch in gates) for k in flags}
                gates.append(dict(labels, **{k: int(v) for k, v in flags.items()}))
    return counts, effects, gates


def score(workers):
    jobs = run_jobs(batch, JOBS, workers)
    rows = [r for part, _ in jobs for r in part]
    assert len(rows) == 576*len(STAGES) == len({
        (r["seed"], r["arm"], r["id"], r["stage"]) for r in rows})
    counts, effects, gates = summarize(rows, jobs[0][1])
    files = [choice_file(c, job) for job in JOBS for c in BRANCHES]
    for name, data in (("people", rows), ("opportunities", counts), ("effects", effects),
                       ("gates", gates)):
        path = OUT/(name+".csv")
        csvout(path, data)
        files.append(path)
    for gate in gates:
        print(gate, flush=True)
    return files
