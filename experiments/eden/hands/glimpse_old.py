"""Opportunity counts from existing 004-G linked observations only."""
from collections import Counter
from itertools import combinations

import canopy_base as G
from canopy_base import np

OUT = G.ROOT / "results" / "glimpse" / "prior"
RECORD = OUT / "record.sha256"
HISTORY = 3 * G.CYCLE


def fruit(history, i, j, begin):
    # history starts three complete cycles before this block.
    start = j - j % G.CYCLE
    colors = history[i[:, None], start[:, None] + np.arange(HISTORY)]
    seen = colors >= 0
    count = seen.sum(1)
    layout = colors.max(1)
    same = (count > 0) & ((colors == layout[:, None]) | ~seen).all(1)
    rounds = seen.reshape(len(i), 3, G.CYCLE).any(2).sum(1)
    lag = np.where(count, 1 + seen[:, ::-1].argmax(1), -1)
    return dict(id=i, tick=begin+j, colors=colors, same=same, layout=np.where(same, layout, -1),
                rounds=rounds, count=count, cycle_lag=lag,
                decision_lag=np.where(count, lag+j-start, -1))


def windows(actor, partner, begin):
    i, j = np.nonzero(np.isin(actor, G.SITES) & (np.arange(actor.shape[1]) % G.DAY >= 4))
    five = j[:, None] + np.arange(-4, 1)
    pos = actor[i[:, None], five]
    peer = partner[i, j]
    visible = (pos >= 0).all(1) & (partner[i[:, None], five] == peer[:, None]).all(1)
    hit = pos == pos[:, -1:]
    count = hit.sum(1)
    keep = visible & np.isin(count, [2, 3])
    # The last tick is a hit. A gap after the first hit implies a return.
    returned = hit.argmax(1) + count < 5
    return dict(id=i[keep], tick=begin+j[keep], peer=peer[keep], pos=pos[keep],
                site=pos[keep, -1], count=count[keep], returned=returned[keep])


def collect():
    groups = {(r["seed"], r["arm"]): r["group"] for r in G.roster()}
    sources = [G.ROSTER]
    fruit_rows, window_rows = [], []
    for seed, arm in G.JOBS:
        for b in (1, 2, 3):
            path = G.folder("linked", b) / "light" / G.token(seed, arm)
            sources.append(path)
            with np.load(path) as z:
                begin = int(z["begin"])
                assert begin == G.BEGIN + b * G.SPAN
                G.eq(z["ids"], np.arange(len(z["dark"])))
                awake, dark = z["awake"], z["dark"]
                colors = np.where(awake & ~z["dim"], z["truth"], -1)
                if b > 1:
                    i, j = np.nonzero(z["first"] & awake & dark[:, None])
                    f = fruit(np.concatenate([tail, colors], axis=1), i, j, begin)
                    w = windows(z["actor"], z["partner"], begin)
                    for rows, data in ((fruit_rows, f), (window_rows, w)):
                        n = len(data["id"])
                        rows.append(dict(data, dark=dark[data["id"]], seed=np.full(n, seed),
                                         arm=np.full(n, arm), group=np.full(n, groups[seed, arm])))
                tail = colors[:, -HISTORY:]

    def stack(rows):
        return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return stack(fruit_rows), stack(window_rows), sources


def cells(data, mask, *keys):
    return Counter(zip(*(data[k][mask] for k in ("seed", "arm", "id", *keys))))


def matches(data, mask, lag):
    bins = [cells(data, mask & data["same"] & (data["rounds"] == n), "layout", "count", lag)
            for n in (1, 2, 3)]
    return [sum((a & b).values()) for a, b in combinations(bins, 2)]


def summarize(f, w):
    fruit_counts, window_counts = [], []
    for group in ("initial", "replication", "all"):
        use = (f["group"] == group) | (group == "all")
        row = dict(group=group, opportunities=use.sum())
        for n in (1, 2, 3):
            row[f"rounds_{n}"] = (use & f["same"] & (f["rounds"] == n)).sum()
        for lag in ("decision_lag", "cycle_lag"):
            row.update(zip((lag+"_"+pair for pair in ("12", "13", "23")), matches(f, use, lag)))
        fruit_counts.append(row)
        for side in ("dark", "all"):
            for n in (2, 3):
                use = ((w["group"] == group) | (group == "all")) & (w["count"] == n)
                if side == "dark":
                    use &= w["dark"]
                stay, back = [cells(w, use & (w["returned"] == flag), "peer", "site")
                              for flag in (False, True)]
                window_counts.append(dict(group=group, side=side, count=n, stay=sum(stay.values()),
                                          returned=sum(back.values()), both_cells=len(stay & back)))
    return fruit_counts, window_counts


def main():
    if not RECORD.exists():
        f, w, sources = collect()
        files = [G.ROOT / name for name in ("glimpse_old.py", "test_glimpse_old.py", "canopy_base.py")]
        for name, data, rows in zip(("fruit", "window"), (f, w), summarize(f, w)):
            raw, report = OUT / (name+".npz"), OUT / (name+".csv")
            G.save(raw, **data)
            G.csvout(report, rows)
            files.extend([raw, report])
        G.snapshot(RECORD, files + sources)
    G.check_snapshot(RECORD)
    for name in ("fruit", "window"):
        print((OUT / (name+".csv")).read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    main()
