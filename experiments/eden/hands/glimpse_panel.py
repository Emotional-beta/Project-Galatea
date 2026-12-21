"""004-H. Paired replays of identical shaded histories on private network copies."""
from glimpse_base import (G, JOBS, token, OUT, folder, Days, eq, save, run_jobs, np,
                          SPAN, CYCLE, QUERY, RHYTHMS, BLOCKS)
from canopy_frozen import observations
from canopy_sense import MASK
import canopy_net as net

ORDER = ("a0", "a1", "b0", "b1")
SNAPSHOTS = [("start", -1)] + [(c, b) for b in range(BLOCKS)
                               for c in ("linked", "reverse", "mixed")]


def select(ids, owners):
    """Candidates arrive chronologically across both periods. Include both endpoints."""
    chosen = []
    counts = []
    for identity in ids:
        ix = np.flatnonzero(owners == identity)
        counts.append(len(ix))
        if len(ix) > 16:
            ix = ix[np.rint(np.linspace(0, len(ix)-1, 16)).astype(int)]
        chosen.extend(ix)
    return np.array(chosen, int), np.array(counts)


def backgrounds(job):
    name = token(*job)
    ids = np.array(sorted(r["id"] for r in G.roster()
                          if (r["seed"], r["arm"]) == job and r["dark"]))
    assert len(ids) == 64
    parts = []
    for b in range(G.BLOCKS-2, G.BLOCKS):
        root = G.folder("linked", b)
        prev = G.previous("linked", b)
        start = Days.load(prev/"body"/name)
        begin = G.BEGIN + b*SPAN
        assert (start.seed, start.arm) == job and start.tick+G.Y["days_start"] == begin
        eq(start.ids[ids], ids)
        with (np.load(prev/"net"/name) as past, np.load(root/"raw"/name) as raw,
              np.load(root/"light"/name) as source):
            for data in (past, raw, source):
                eq(data["ids"], start.ids)
            assert past["tick"] == raw["begin"] == source["begin"] == begin
            eq(np.flatnonzero(source["dark"]), ids)
            trail = past["trace"][ids]
            pos, body = raw["pos"][ids], raw["trace"][ids]
            light = {k: source[k][ids] for k in ("awake", "dim", "actor", "mark", "truth")}
        stream = observations(start, ids, pos, body, light)
        for j, (x, seen, awake) in enumerate(stream):
            slot = j % CYCLE
            if slot == 0:
                window = slice(j, j+QUERY+1)
                ix = np.flatnonzero((light["awake"][:, window] & light["dim"][:, window]).all(1))
                initial = trail[ix]
                frames = []
            if slot <= QUERY:
                frames.append((x[ix], seen[ix], awake[ix]))
            if slot == QUERY:
                parts.append(dict(id=ids[ix], tick=np.full(len(ix), begin+j-QUERY),
                                  trace=initial, **{key: np.stack(values, axis=1)
                                  for key, values in zip(("x", "seen", "awake"), zip(*frames))}))
            trail = .85*trail + .15*x.reshape(len(ids), net.D)
        with np.load(root/"net"/name) as end:
            eq(end["ids"], start.ids)
            assert end["tick"] == begin+SPAN
            eq(trail, end["trace"][ids])
    selected, eligible = select(ids, np.concatenate([p["id"] for p in parts]))
    clips = {key: np.concatenate([p[key] for p in parts])[selected] for key in parts[0]}
    assert clips["awake"].all() and not clips["seen"][:, :, 6].any()
    eq(clips["x"][:, :, 6], 0.)
    return dict(ids=ids, eligible=eligible, clips=np.minimum(eligible, 16), **clips)


def replay(snapshot, clips, frozen=False):
    """Each clip has four adjacent copies, in ORDER. Discard the query update."""
    owners = np.repeat(clips["id"], 4)
    state = {k: snapshot[k][owners] for k in ("w", "v", "count")}
    fixed = {k: a.copy() for k, a in state.items()} if frozen else {}
    state["trace"] = clips["trace"].repeat(4, axis=0)
    for j in range(QUERY+1):
        x, seen, awake = (clips[k][:, j].repeat(4, axis=0) for k in ("x", "seen", "awake"))
        for r, slots in enumerate(RHYTHMS):
            if j in slots:
                for color in (0, 1):
                    rows = slice(2*r+color, None, 4)
                    x[rows, 6] = (2*color-1, 1-2*color)
                    seen[rows, 6] = True
        pred = net.step(state, x, seen, awake, MASK)[0]
        for k, a in fixed.items():
            state[k][:] = a
    return np.clip(.5+.5*pred[:, 6, 0], 0., 1.).reshape(-1, 4)


def records(job, clips, c, b, prob):
    rows = []
    for identity in clips["ids"]:
        values = prob[clips["id"] == identity]
        means = values.mean(0).tolist() if len(values) else [.5]*4
        a0, a1, b0, b1 = means
        rows.append(dict(seed=int(job[0]), arm=job[1], id=int(identity), condition=c,
                         block=b, clips=len(values), **dict(zip(ORDER, means)),
                         a_score=.5+.5*(a1-a0), b_score=.5+.5*(b1-b0)))
    return rows


def batch(job):
    name = token(*job)
    clips = backgrounds(job)
    rows, prob, frozen = [], [], []
    for c, b in SNAPSHOTS:
        root = G.folder("linked", G.BLOCKS-1) if c == "start" else folder(c, b)
        with np.load(root/"net"/name) as snapshot:
            eq(snapshot["ids"][clips["ids"]], clips["ids"])
            assert snapshot["tick"] == G.END + (b+1)*SPAN
            prob.append(replay(snapshot, clips))
            frozen.append(replay(snapshot, clips, frozen=True))
        assert np.isfinite(prob[-1]).all() and np.isfinite(frozen[-1]).all()
        eq(frozen[-1], np.broadcast_to(frozen[-1][:, :1], frozen[-1].shape))
        rows.extend(records(job, clips, c, b, prob[-1]))
    path = OUT/"panel"/name
    condition, block = zip(*SNAPSHOTS)
    save(path, **clips, condition=condition, block=block, order=ORDER,
         prob=np.stack(prob), frozen=np.stack(frozen))
    return rows, path


def panel(workers):
    batches = run_jobs(batch, JOBS, workers)
    return [row for rows, _ in batches for row in rows], [path for _, path in batches]
