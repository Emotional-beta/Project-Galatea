"""004-B. Select historical four-contact clips without consulting child outcomes."""
from meeting import ASSIGN, MAIN, OLD, OUT, T0, T3, csvout, digest, np, read, token
from device import START, mechanism
from collections import defaultdict


def history(path, checksum, begin, end, rows):
    assert digest(path) == checksum, path
    with np.load(path, allow_pickle=False) as data:
        assert int(data["begin"]) == begin
        ids = data["ids"]
        lookup = {int(x): j for j, x in enumerate(ids)}
        assert len(lookup) == len(ids)
        ix = [lookup[int(r["elder_id"])] for r in rows]
        for k in ("kind", "rule"):
            np.testing.assert_array_equal(data[k][ix], [int(r[k]) for r in rows])
        fields = {k: data[k][ix] for k in ("op", "phase", "drop", "loaded")}
        assert all(a.shape == (len(rows), end-begin) for a in fields.values())
        return fields


def select(rule, op, phase, drop, loaded):
    candidates = []
    # A preceding gap excludes clipped longer runs. One trailing frame verifies the basket.
    for j in np.flatnonzero(drop[:-1]):
        i = j-3
        if i < 1 or op[i-1] >= 0 or (op[i:j+1] < 0).any():
            continue
        seq = op[i:j+1]
        assert (seq <= 1).all() and list(phase[i:j+1]) == [0, 1, 0, 1]
        assert not loaded[i:j+1].any() and loaded[j+1] and op[j+1] < 0
        assert not drop[i:j].any()
        # Replay from reset, then omit the first two contacts and replay from reset.
        a, b, c, d = map(int, seq)
        assert not mechanism(rule, a, b) and mechanism(rule, c, d)
        candidates.append((START+int(i), f"{a}{b}{c}{d}"))
    start, pattern = candidates[-1] if candidates else (-1, "")
    return dict(start=start, pattern=pattern, candidates=len(candidates))


def clips():
    rows = sorted(read(ASSIGN), key=lambda r: (int(r["seed"]), int(r["id"])))
    first = {r["file"]: r["trial_sha256"] for r in read(OLD/"life-all.csv")
             if r["branch"] == "main"}
    second = {r["file"]: r["trial"] for r in read(OUT/"elders.csv")}
    by_file = defaultdict(dict)
    for r in rows:
        name = token(int(r["elder_seed"]), r["elder_arm"])
        by_file[name][r["elder_id"]] = r
    chosen = {}
    for name, group in by_file.items():
        elders = list(group.values())
        earlier = history(OLD/"main"/"trial"/name, first[name], START, T0, elders)
        later = history(MAIN/"trial"/name, second[name], T0, T3, elders)
        for i, r in enumerate(elders):
            traces = {k: np.concatenate((earlier[k][i], later[k][i])) for k in earlier}
            chosen[r["cluster"]] = select(int(r["rule"]), **traces)
    assert len(chosen) == 96 and len(rows) == 384
    return [dict(**r, **chosen[r["cluster"]]) for r in rows]


def build(path):
    rows = clips()
    csvout(path, rows)
    return rows
