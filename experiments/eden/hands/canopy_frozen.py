"""004-G supplement. Compare learned and fixed hidden weights on recorded linked histories."""
from canopy_base import (BEGIN, BLOCKS, Days, JOBS, OUT, SPAN, Y, csvout, eq,
                         folder, np, previous, roster, run_jobs, token)
import canopy_net as net
from canopy_score import bootstrap
from canopy_sense import MASK, NAMES, accumulate, no_trail, observe
from visit_stats import denominator


TARGETS = ((0, 4), (4, 0))
METRICS = ("place_gap", "neighbor_gap", "place_loss", "neighbor_loss", "fruit_brier")


def observations(start, ids, pos, trace, light):
    """Read before the action. Trace column 7 rounds sleep pressure to float32."""
    eq(pos[:, 0], start.y.pos[ids])
    eq(pos[:, 1:], trace[:, :-1, 0])
    nap = trace[..., 5] == 13
    eq(light["awake"][:, 0], ~start.asleep[ids])
    eq(light["awake"][:, 1:], ~nap[:, :-1])
    pressure = start.s[ids].copy()
    energy, hand = start.y.energy[ids], start.y.obj[ids]
    decay = np.exp(-1/(6*start.sleep_tau))
    rise = np.exp(-1/(6*16))
    for j in range(pos.shape[1]):
        awake = light["awake"][:, j]
        color = np.where(awake & ~light["dim"][:, j], light["truth"][:, j], -1)
        x, seen = observe(pos[:, j], energy, pressure, hand, start.tick+j, awake,
                          light["actor"][:, j], light["mark"][:, j], color)
        yield x, seen, awake
        energy, hand = trace[:, j, 6].astype(float), trace[:, j, 1:3]
        pressure = np.where(nap[:, j], pressure*decay, 1-(1-pressure)*rise)


def replay(state, stream, rank, fixed=None):
    """Continue one learner batch in place. Only the live replay needs auxiliary forecasts."""
    n = len(state["w"])
    nobs = np.zeros_like(state["count"])
    loss = np.zeros((n, net.G))
    penalty = np.zeros((n, net.G, net.H))
    lesion = np.zeros((n, net.G, net.G))
    forecasts = []
    for x, seen, awake in stream:
        if fixed is None:
            before = no_trail(state["w"], state["v"], state["trace"], x)
        pred, masked, parts, removed = net.step(state, x, seen, awake, MASK, rank)
        if fixed is not None:
            state["w"][:] = fixed
        accumulate(seen, x, pred, parts, removed, nobs, loss, penalty, lesion)
        raw = pred[:, 6, :1] if fixed is not None else np.column_stack(
            (pred[:, 6, 0], masked[:, 6, 0], before))
        forecasts.append(np.where(awake[:, None], np.clip(.5+.5*raw, 0., 1.), .5))
    if rank is None:
        rank = np.argsort(-penalty, axis=2, kind="stable")[:, :, :4].astype("i4")
    result = dict(rank=rank, nobs=nobs, loss=loss, penalty=penalty, lesion=lesion)
    for key, values in zip(("prob", "blind", "now"), np.stack(forecasts).T):
        result[key] = values
    return result


def check_live(name, block, state, result, saved, light, ids):
    for key, value in {**state, **result}.items():
        expected = light[key] if key in ("prob", "blind", "now") else saved[key][ids]
        np.testing.assert_array_equal(value, expected, err_msg=f"{name} period {block+1} {key}")


def held(result, light):
    mask = light["first"] & light["awake"]
    assert light["dim"][mask].all()
    loss = np.where(mask, (result["prob"]-light["truth"])**2, 0.)
    return dict(nobs=result["nobs"], lesion=result["lesion"], loss=result["loss"],
                opportunities=mask.sum(1), brier=loss.sum(1))


def metrics(periods):
    total = {key: sum(part[key] for part in periods) for key in periods[0]}
    count = total["nobs"]
    assert (count[:, [0, 4]] > 0).all()
    values = dict(opportunities=total["opportunities"],
                  fruit_brier=total["brier"]/np.maximum(total["opportunities"],1))
    for g, h in TARGETS:
        own = total["lesion"][:, g, g]/count[:, g]
        other = total["lesion"][:, g, h]/count[:, g]
        values[NAMES[g]+"_n"] = count[:, g]
        values[NAMES[g]+"_gap"] = own-other
        values[NAMES[g]+"_loss"] = total["loss"][:, g]/count[:, g]
    return values


def batch(job):
    rows = sorted((r for r in roster() if r["dark"] and (r["seed"], r["arm"]) == job),
                  key=lambda r: r["id"])
    ids = np.array([r["id"] for r in rows])
    assert len(ids) == 64
    name = token(*job)
    states = {model: net.empty(job[0], ids) for model in ("live", "fixed")}
    initial = states["fixed"]["w"].copy()
    ranks = dict.fromkeys(states)
    late = {model: [] for model in states}
    for b in range(BLOCKS):
        root = folder("linked", b)
        start = Days.load(previous("linked", b)/"body"/name)
        begin = BEGIN+b*SPAN
        assert (start.seed, start.arm) == job and start.tick+Y["days_start"] == begin
        eq(start.ids[ids], ids)
        with np.load(root/"raw"/name) as raw, np.load(root/"light"/name) as source:
            for data in (raw, source):
                eq(data["ids"], start.ids)
                assert data["begin"] == begin
            eq(np.flatnonzero(source["dark"]), ids)
            pos, trace = raw["pos"][ids], raw["trace"][ids]
            assert pos.shape == (len(ids), SPAN)
            light = {k: source[k][ids] for k in ("actor", "mark", "awake", "dim", "truth",
                                                 "first", "prob", "blind", "now")}
        for model, state in states.items():
            stream = observations(start, ids, pos, trace, light)
            result = replay(state, stream, ranks[model], initial if model == "fixed" else None)
            if model == "live":
                with np.load(root/"net"/name) as saved:
                    eq(saved["ids"], start.ids)
                    assert saved["tick"] == begin+SPAN
                    check_live(name, b, state, result, saved, light, ids)
            if b == 1:
                ranks[model] = result["rank"]
            if b >= 2:
                late[model].append(held(result, light))
    for model in states:
        values = metrics(late[model])
        for i, row in enumerate(rows):
            for key, arr in values.items():
                row[model+"_"+key if key in METRICS else key] = arr[i].item()
            for g, _ in TARGETS:
                row[model+"_"+NAMES[g]+"_rank"] = " ".join(map(str, ranks[model][i, g]))
    return rows


def summarize(rows):
    result = []
    for group in ("initial", "replication", "pooled"):
        sample = [r for r in rows if group == "pooled" or r["group"] == group]
        common = dict(group=group, **denominator(sample))
        live, fixed = (np.array([[r[m+"_"+k] for k in METRICS] for r in sample])
                       for m in ("live", "fixed"))
        values = np.column_stack((live, fixed, live-fixed))
        assert np.isfinite(values).all()
        intervals = iter(bootstrap(sample, values, seed=404515))
        for model in ("live", "fixed", "live-fixed"):
            for metric in METRICS:
                mean, lo, hi = next(intervals)
                result.append(dict(common, metric=metric, model=model, mean=mean, lo=lo, hi=hi))
    return result


def freeze(workers):
    if not __debug__:
        raise RuntimeError("Run with assertions")
    rows = [r for part in run_jobs(batch, JOBS, workers) for r in part]
    assert len(rows) == len({(r["seed"], r["arm"], r["id"]) for r in rows}) == 576
    summary = summarize(rows)
    files = [OUT/"frozen_people.csv", OUT/"frozen.csv"]
    csvout(files[0], rows)
    csvout(files[1], summary)
    return files
