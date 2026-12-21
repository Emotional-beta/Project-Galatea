"""004-H. Carry two independent one-step omissions across linked period boundaries."""
from glimpse_base import (BEGIN, BLOCKS, CYCLE, Days, JOBS, OUT, SPAN, Y, eq, folder,
                          np, previous, roster, run_jobs, save, token)
from canopy_frozen import observations
from canopy_sense import MASK
import canopy_net as net


def histories(job, ids, state):
    """Check the live replay at every period end before yielding the next observation."""
    name = token(*job)
    for b in range(BLOCKS):
        root = folder("linked", b)
        start = Days.load(previous("linked", b)/"body"/name)
        begin = BEGIN+b*SPAN
        assert (start.seed, start.arm) == job and start.tick+Y["days_start"] == begin
        eq(start.ids[ids], ids)
        with np.load(root/"raw"/name) as raw, np.load(root/"light"/name) as saved:
            for data in (raw, saved):
                eq(data["ids"], start.ids)
                assert data["begin"] == begin
            eq(np.flatnonzero(saved["dark"]), ids)
            pos, body = raw["pos"][ids], raw["trace"][ids]
            light = {k: saved[k][ids] for k in ("truth", "awake", "dim", "actor", "mark", "prob")}
        stream = observations(start, ids, pos, body, light)
        actual = np.empty((len(ids), SPAN))
        for j, frame in enumerate(stream):
            actual[:, j] = yield b, begin+j, frame, light["truth"][:, j]
        eq(actual, light["prob"])
        with np.load(root/"net"/name) as end:
            eq(end["ids"], start.ids)
            assert end["tick"] == begin+SPAN
            for key, value in state.items():
                eq(value, end[key][ids])


def omit(state, x, seen, awake):
    fork = {k: v.copy() for k, v in state.items()}
    x, seen = x.copy(), seen.copy()
    x[:, 6] = 0.
    seen[:, 6] = False
    net.step(fork, x, seen, awake, MASK)
    return fork


def advance(state, frame):
    y = net.step(state, *frame, MASK)[0]
    return np.where(frame[2], np.clip(.5+.5*y[:, 6, 0], 0., 1.), .5)


def replay(ids, state, stream):
    parts = []
    pending = None
    item = next(stream)
    while True:
        b, tick, frame, truth = item
        x, seen, awake = frame
        slot = (tick-BEGIN) % CYCLE
        if slot in (22, 23, 0):
            eq(seen[:, 6], awake)
        if slot == 22:
            old = truth.copy()
            eligible = awake.copy()
            pending = omit(state, *frame)
        elif slot == 23:
            eq(old, truth)
            eligible &= awake
            q_stay = advance(pending, frame)
            pending = omit(state, *frame)
        p = advance(state, frame)
        if slot == 23:
            p_stay = p
        elif slot == 0 and pending is not None:
            use = eligible & awake
            q_fresh = advance(pending, frame)
            parts.append(dict(block=np.full(use.sum(), b), tick=np.full(use.sum(), tick),
                              id=ids[use], truth_old=old[use], truth_new=truth[use],
                              p_stay=p_stay[use], p_fresh=p[use],
                              q_stay=q_stay[use], q_fresh=q_fresh[use]))
            pending = None
        try:
            item = stream.send(p)
        except StopIteration:
            break
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def batch(job):
    name = token(*job)
    ids = np.array(sorted(p["id"] for p in roster()
                          if p["dark"] and (p["seed"], p["arm"]) == job))
    assert len(ids) == 64
    with np.load(previous("linked", 0)/"net"/name) as start:
        eq(start["ids"][ids], ids)
        assert start["tick"] == BEGIN
        state = {k: start[k][ids] for k in ("w", "v", "count", "trace")}
    data = replay(ids, state, histories(job, ids, state))
    dest = OUT/"triplets"/name
    save(dest, **data)
    return dest


def triplets(workers):
    return run_jobs(batch, JOBS, workers)
