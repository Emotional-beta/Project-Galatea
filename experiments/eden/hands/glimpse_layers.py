"""004-H. Attribute the standardized panel probabilities in a fixed order of connections."""
from glimpse_base import (G, JOBS, OUT, QUERY, RHYTHMS, SPAN, csvout, eq, folder, np,
                          readnp, roster, run_jobs, save, token)
from glimpse_panel import ORDER, SNAPSHOTS
from glimpse_score import GROUPS, describe, sample
from canopy_sense import MASK
import canopy_net as net


TERMS = ("frozen", "shared", "eye1", "eye2", "eye3", "eye4", "total")
METRICS = tuple(f"{k}_{term}" for k in ("a", "b", "gap", "direction") for term in TERMS)


def decompose(snapshot, clips, frozen, prob):
    """Keep five versions of the fruit readout. Evaluate all at the same pre-query state."""
    eq(frozen, np.broadcast_to(frozen[:, :1], frozen.shape))
    owners = clips["id"].repeat(4)
    state = {k: snapshot[k][owners] for k in ("w", "v", "count")}
    state["trace"] = clips["trace"].repeat(4, axis=0)
    eyes = np.tile(RHYTHMS.repeat(2, axis=0), (len(clips["id"]), 1))
    signs = np.tile([[-1., 1.], [1., -1.]], (2*len(clips["id"]), 1))
    readouts = np.empty((len(owners), 5, 2, net.H+1))
    readouts[:, 0] = state["v"][:, 12:14]
    for j in range(QUERY):
        x, seen, awake = (clips[k][:, j].repeat(4, axis=0) for k in ("x", "seen", "awake"))
        rows, eye = np.nonzero(eyes == j)
        x[rows, 6] = signs[rows]
        seen[rows, 6] = True
        net.step(state, x, seen, awake, MASK)
        readouts[rows, eye+1] = state["v"][rows, 12:14]
    eq(readouts[:, 4], state["v"][:, 12:14])
    query = tuple(clips[k][:, QUERY].repeat(4, axis=0) for k in ("x", "seen", "awake"))
    cumulative = [frozen]
    for eye in range(5):
        # step also learns after reading, so give each read its own disposable state.
        copy = {k: v.copy() for k, v in state.items()}
        copy["v"][:, 12:14] = readouts[:, eye]
        pred = net.step(copy, *query, MASK)[0]
        cumulative.append(np.clip(.5+.5*pred[:, 6, 0], 0., 1.).reshape(-1, 4))
    eq(cumulative[-1], prob)
    increments = np.diff(np.stack(cumulative, axis=-1), axis=-1)
    np.testing.assert_allclose(increments.sum(-1), prob-frozen, rtol=0., atol=1e-15)
    return np.concatenate((frozen[..., None], increments, prob[..., None]), axis=-1)


def person(values, flip, condition):
    """Only frozen and total are levels. All other terms are signed probability changes."""
    mean = values.mean(0) if len(values) else np.zeros((4, len(TERMS)))
    scores = .5*(mean[1::2]-mean[::2])
    scores[:, [0, -1]] += .5
    a, b = scores
    sign = 1-2*(int(flip) ^ int(condition == "reverse"))
    return dict(zip(METRICS, np.concatenate((a, b, b-a, sign*(b-a))).tolist()))


def batch(job):
    name = token(*job)
    clips = readnp(OUT/"panel"/name)
    eq(clips["order"], ORDER)
    eq(clips["condition"], [c for c, b in SNAPSHOTS])
    eq(clips["block"], [b for c, b in SNAPSHOTS])
    eq(clips["awake"], True)
    eq(clips["seen"][:, :, 6], False)
    eq(clips["x"][:, :, 6], 0.)
    people = sorted((p for p in roster() if p["dark"] and (p["seed"], p["arm"]) == job),
                    key=lambda p: p["id"])
    eq(clips["ids"], [p["id"] for p in people])
    eq(clips["id"], np.repeat(clips["ids"], clips["clips"]))
    rows, values = [], []
    for index, (c, b) in enumerate(SNAPSHOTS):
        root = G.folder("linked", G.BLOCKS-1) if c == "start" else folder(c, b)
        with np.load(root/"net"/name) as netfile:
            eq(netfile["ids"][clips["ids"]], clips["ids"])
            assert netfile["tick"] == G.END+(b+1)*SPAN
            terms = decompose(netfile, clips, clips["frozen"][index], clips["prob"][index])
        values.append(terms)
        for p in people:
            selected = terms[clips["id"] == p["id"]]
            rows.append(dict(p, condition=c, block=b, clips=len(selected),
                             **person(selected, p["flip"], c)))
    dest = OUT/"layers"/name
    labels = {k: clips[k] for k in ("ids", "clips", "id", "tick", "condition", "block", "order")}
    save(dest, **labels, terms=TERMS, values=np.stack(values))
    return rows, dest


def separate(rows):
    """Pair opposite assignments within a person before any interval is computed."""
    seen = {(r["seed"],r["arm"],r["id"],r["condition"],r["block"]):r for r in rows}
    assert len(rows)==len(seen)
    effects = []
    for x in rows:
        if x["condition"] not in ("start","linked"):
            continue
        key = x["seed"],x["arm"],x["id"]
        b = x["block"]
        base = seen[*key,"start",-1]
        y = x if b<0 else seen[*key,"reverse",b]
        assert x["clips"]==y["clips"]==base["clips"] and x["flip"]==y["flip"]==base["flip"]
        result = {k:x[k] for k in x if k not in METRICS and k!="condition"}
        for term in TERMS:
            a,rev = x["gap_"+term],y["gap_"+term]
            result["fixed_"+term] = .5*(a+rev)
            result["reversal_"+term] = .5*(a-rev)*(1-2*int(x["flip"]))
            result["drift_"+term] = .5*(a+rev)-base["gap_"+term]
        effects.append(result)
    return effects


def layers(workers):
    batches = run_jobs(batch, JOBS, workers)
    rows = [r for records, _ in batches for r in records]
    summary = []
    for c, b in SNAPSHOTS:
        panel = [r for r in rows if (r["condition"], r["block"]) == (c, b)]
        assert len(panel) == 576
        for group in GROUPS:
            labels = dict(group=group, condition=c, block=b)
            summary.extend(describe(sample(panel, group), METRICS, labels, seed=404611))
    people, table = OUT/"layers_people.csv", OUT/"layers.csv"
    csvout(people, rows)
    csvout(table, summary)
    effects = separate(rows)
    keys = tuple(p+"_"+k for p in ("fixed","reversal","drift") for k in TERMS)
    paired = []
    for b in sorted({b for c,b in SNAPSHOTS}):
        data = [r for r in effects if r["block"]==b]
        assert len(data)==576
        for group in GROUPS:
            paired.extend(describe(sample(data,group), keys, dict(group=group,block=b), seed=404611))
    paired_people,combined = OUT/"layers_paired_people.csv", OUT/"layers_paired.csv"
    csvout(paired_people,effects)
    csvout(combined,paired)
    return [dest for _, dest in batches]+[people,table,paired_people,combined]
