"""Score a frozen interview on saved and independently re-drawn futures."""
import argparse
from itertools import product
from metrics import (a, np, boot, interval, SEL, WEIGHTS, LAG2D, PRIMARY, OUT, write,
                     risk_table, check_exact, training)


def observed(note, endpoint):
    """Strict pre-action histories, in each garden and for each tool."""
    device = np.zeros((len(note), 4, 4, 4), dtype=np.int8)
    rows, contrast, actions = [], [], []
    for r, t in zip(*np.nonzero(note[:, :, 3] >= 0)):
        site, A, B, choice, event = note[r, t]
        assert site >= 0 and A >= 0 and choice in (A, B) and event in (0, 1)
        mem = device[r, site]
        if B >= 0 and mem[A, 0] and mem[B, 0] and (mem[A] != mem[B]).any():
            rows.append(r)
            contrast.append(mem[A]-mem[B])
            actions.append(choice == A)
        mem[choice, :-1] = mem[choice, 1:].copy()
        mem[choice, -1] = 2*int(event)-1
    np.testing.assert_array_equal(device, endpoint.finger)
    return np.array(rows, dtype=int), np.asarray(contrast, int).reshape(-1, 4), np.array(actions, float)


def field(tr, te, seed, stream):
    # Lag estimates depend on the interview only. Event logs supply the pair on the table.
    lag_avg = (tr["fit"][:, 0]@a.PROJECTION).mean(0)
    slopes = WEIGHTS[0, 1:]
    corners = WEIGHTS[0, 0]+np.array(list(product((0., 1.), repeat=4)))@slopes
    assert np.max(np.abs(corners).sum(1))*2 <= .5
    measures = []
    for j, arm in enumerate(a.ARMS):
        _, final, path = a.sources(seed, arm, stream)
        q = a.Meadow.load(final)
        np.testing.assert_array_equal(te["island"][j::3], q.ids)
        with np.load(path) as data:
            np.testing.assert_array_equal(data["ids"], q.ids)
            rows, contrast, actual = observed(data["note"], q)
        x = te["X"][j::3, :][:, SEL]
        idx = 3*rows+j
        lag = WEIGHTS[0, 0]+x@slopes
        hats = .5+np.sum(lag[rows]*contrast, axis=1)
        extra = ((x[rows]*(1-x[rows])/8)*(contrast@slopes.T)**2).sum(1)
        base = .5+contrast@lag_avg
        assert ((base >= 0) & (base <= 1)).all()
        subset = (contrast[:, -1] == 0) & (contrast.sum(1) == 0)
        measures.append(np.column_stack((idx, subset, (hats-actual)**2+extra, (base-actual)**2,
                                          actual)))
    all_rows = np.concatenate(measures)
    results = []
    for subset in ("all", "same_count_last"):
        z = all_rows if subset == "all" else all_rows[all_rows[:, 1] == 1]
        n = len(te["X"])
        key = z[:, 0].astype(int)
        count = np.bincount(key, minlength=n)
        mask = (count > 0).reshape(-1, 3)
        people = mask.any(1)
        row = dict(seed=seed, stream=stream, subset=subset, contacts=len(z),
                   arms=int(mask.sum()), ids=int(people.sum()), mean="", base="", measured="",
                   gain="", low="", high="")
        if len(z):
            def reduce(col):
                v = np.bincount(key, weights=z[:, col], minlength=n)/np.maximum(count, 1)
                return v.reshape(-1, 3)[people].sum(1)/mask[people].sum(1)
            base, pred = reduce(3), reduce(2)
            lo, hi = interval(base-pred, boot(seed, len(pred)))
            row.update(mean=reduce(4).mean(), base=base.mean(), measured=pred.mean(),
                       gain=(base-pred).mean(), low=lo, high=hi)
        results.append(row)
    return results


def main(dev=False):
    check_exact()
    tr = training()
    packs = [[], [], [], [], []]
    for seed in (a.DEV if dev else a.TEST):
        for stream in (("original",) if dev else ("original", "independent")):
            test = a.data([seed], stream)
            outputs = risk_table(tr, test, seed, stream)
            for dest, src in zip(packs[:4], outputs, strict=True):
                dest.extend(src)
            packs[-1].extend(field(tr, test, seed, stream))
            print("Scored", seed, stream, len(test["X"])//3, "identities", flush=True)
    for name, rows in zip(("scores", "within", "panels", "predictions", "field"), packs, strict=True):
        if dev and name in ("predictions", "panels"):
            continue
        write(("dev_" if dev else "")+name, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", action="store_true")
    main(parser.parse_args().development)

