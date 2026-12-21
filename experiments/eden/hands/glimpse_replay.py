"""004-H. Reconstruct natural decisions and change only the timing of four identical views."""
from glimpse_base import (BEGIN, BLOCKS, CYCLE, CYCLES, DAY, Days, JOBS, OUT, QUERY,
                          RHYTHMS, SPAN, STUDY, Y, eq, file_plan, folder, layout, np,
                          previous, readnp, run_jobs, save, source, token)
from canopy_frozen import observations
from canopy_motor import motor
from canopy_sense import MASK, no_trail
import canopy_net as net


def path(c, job):
    return OUT/"choices"/c/token(*job)


def classify(light, rhythm):
    n, rounds = rhythm.shape

    def cycles(key):
        return light[key].reshape(n, rounds, CYCLE)

    awake, near, dim = map(cycles, ("awake", "near", "dim"))
    visible = awake & ~dim
    exact = (awake & ~near)[:, :, :QUERY+1].all(2)
    times = RHYTHMS[rhythm]
    expected = (times[..., None] == np.arange(QUERY+1)).any(2)
    eq(visible[exact, :QUERY+1], expected[exact])
    four = np.take_along_axis(cycles("truth"), times, axis=2)
    same = exact & (four == four[:, :, :1]).all(2)
    return dict(four=four, exact=exact, same=same, nseen=visible[:, :, :QUERY].sum(2),
                seen_after=visible[:, :, QUERY:].any(2))


def forecasts(state, stream, same, rhythm):
    """Advance the recorded trajectory. Fork before slot zero, keeping all nonfruit inputs."""
    n, rounds = same.shape
    out = np.empty((n, rounds*CYCLE, 3))
    peer = np.empty((n, rounds*CYCLE, 2))
    alt = np.full(same.shape, np.nan)
    for j, (x, seen, awake) in enumerate(stream):
        r, slot = divmod(j, CYCLE)
        if slot == 0:
            ix = np.flatnonzero(same[:, r])
            fork = {k: v[ix] for k, v in state.items()}
            slots = RHYTHMS[1-rhythm[ix, r]]
            color = x[ix, 6]
        if len(ix) and slot <= QUERY:
            other, mask = x[ix], seen[ix]
            if slot < QUERY:
                on = (slots == slot).any(1)
                other[:, 6] = color*on[:, None]
                mask[:, 6] = on
            y = net.step(fork, other, mask, awake[ix], MASK)[0]
            if slot == QUERY:
                alt[ix, r] = np.clip(.5+.5*y[:, 6, 0], 0., 1.)
        now = no_trail(state["w"], state["v"], state["trace"], x)
        y, blind = net.step(state, x, seen, awake, MASK)[:2]
        peer[:, j] = y[:, 4]
        raw = np.column_stack((y[:, 6, 0], blind[:, 6, 0], now))
        out[:, j] = np.where(awake[:, None], np.clip(.5+.5*raw, 0., 1.), .5)
    eq(np.isfinite(alt), same)
    return out, peer, alt


def period(c, job, b):
    name = token(*job)
    root, prev = folder(c, b), previous(c, b)
    meta = readnp(file_plan(job[0], b))
    ids = np.flatnonzero(meta["dark"])
    begin = BEGIN+b*SPAN
    start = Days.load(prev/"body"/name)
    assert (start.seed, start.arm) == job and len(ids) == 64
    assert start.tick+Y["days_start"] == meta["begin"] == begin
    eq(start.ids, meta["ids"])
    eq(start.ids[ids], ids)
    with (np.load(prev/"net"/name) as past, np.load(root/"raw"/name) as recorded,
          np.load(root/"light"/name) as saved, np.load(root/"tool"/name) as tool):
        for data in (past, recorded, saved, tool):
            eq(data["ids"], start.ids)
        assert past["tick"] == recorded["begin"] == saved["begin"] == begin
        eq(saved["dark"], meta["dark"])
        eq(saved["mirror"], meta["mirror"])
        state = {k: past[k][ids] for k in ("w", "v", "count", "trace")}
        raw = {k: recorded[k][ids] for k in ("pos", "trace", "d", "full", "holding")}
        light = {k: saved[k][ids] for k in ("awake", "dim", "near", "truth", "actor", "mark",
                                            "prob", "blind", "now", "partner", "opts", "fertile")}
        logged = saved["peer_prediction"]
        assert logged.shape == (128, SPAN, 2) and logged.dtype == np.float64
        kind = tool["kind"][ids]
    truth, planned = layout(meta, c)
    eq(light["truth"], truth[ids])
    eq(light["partner"], meta["partner"][ids].repeat(DAY, axis=1))
    pre = np.arange(SPAN)%CYCLE <= QUERY
    eq(~light["dim"][:, pre], (planned[ids] | light["near"])[:, pre])
    rhythm = meta["rhythm"][ids]
    data = classify(light, rhythm)
    stream = observations(start, ids, raw["pos"], raw["trace"], light)
    out, peer, alt = forecasts(state, stream, data["same"], rhythm)
    for col, key in enumerate(("prob", "blind", "now")):
        eq(out[:, :, col], light[key])
    eq(peer, logged[ids])
    with np.load(root/"net"/name) as end:
        eq(end["ids"], start.ids)
        assert end["tick"] == begin+SPAN
        for key, value in state.items():
            eq(value, end[key][ids])

    q = np.arange(QUERY, SPAN, CYCLE)
    i, r = np.nonzero(data["same"])
    choice = np.full(alt.shape, -2, "i1")
    choice[i, r] = motor(start, ids, raw, light, kind, i, q[r], alt[i, r, None])[:, 0]
    data.update(id=ids[:, None], tick=begin+q, block=b, mirror=meta["mirror"][ids, None],
                flip=meta["flip"][ids, None], rhythm=rhythm, renew=source(meta, c)[ids],
                fertile=light["fertile"][:, None], alt_prob=alt, alt_choice=choice,
                endpos=raw["trace"][:, q, 0].astype("i1"))
    for k in ("partner", "truth", "awake", "dim", "actor", "prob", "blind", "now", "opts"):
        data[k] = light[k][:, q]
    result = {k: np.broadcast_to(v, alt.shape).ravel() for k, v in data.items()
              if k not in ("four", "opts")}
    result["four"] = data["four"].reshape(-1, 4)
    result["opts"] = data["opts"].reshape(-1, 6)
    return result


def batch(args):
    c, job = args
    parts = [period(c, job, b) for b in range(BLOCKS)]
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    assert all(len(v) == 64*CYCLES*BLOCKS for v in data.values())
    dest = path(c, job)
    save(dest, **data)
    return dest


def replay(workers):
    return run_jobs(batch, [(c, job) for c in STUDY for job in JOBS], workers)
