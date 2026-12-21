"""Day 45 prediction with matched history inputs and explicit context ablations."""
import csv
from argparse import ArgumentParser

from replay import observation, event_data, _hidden
from common import DAY, OUT, TEST, TRAIN, Results, cohort, np, write
from yard import D, RAMP


def features(ctx, code, area):
    hand = ctx // 5
    return dict(code=code, hand=hand, area=area, context=ctx,
                hand_code=hand*81+code, area_code=area*81+code, table=ctx*81+code)


def events(p):
    """Build all five network forecasts before observing which region is sampled."""
    total = pushes = ramp = unchanged = 0
    for _ in range(DAY):
        before = observation(p)
        pos, _, _, mem = before
        hidden = _hidden(p.y, mem)
        logits = (hidden*p.y.u[:, None, :8]).sum(2) + p.y.u[:, 8, None]
        forecast = 1/(1+np.exp(-logits))
        act = p.step()[:, 5].astype(int)
        ctx, code, area, _, event = event_data(p, before, act)
        rows = np.flatnonzero(act < 10)

        # Separate oracle. A push starts on the object's cell; the ramp can
        # send the object back to that same cell even after a legal push.
        push = (act >= 5) & (act <= 8)
        dst = D[pos[push], act[push]-5]
        rule = (act == 4) | (act == 9)
        rule[push] = RAMP[dst] != pos[push]
        np.testing.assert_array_equal(rule[rows], event[rows])
        total += len(rows)
        pushes += len(dst)
        ramp += int((RAMP[dst] != dst).sum())
        unchanged += int((~rule[push]).sum())
        keys = features(ctx[rows], code[rows], area[rows])
        yield rows, keys, forecast[rows, area[rows]], rule[rows].astype(float), event[rows]
    print(p.seed, dict(active=total, pushes=pushes, ramp=ramp, unchanged_push=unchanged))


def train(p):
    hits, totals = np.zeros((2, 15, 81))
    for _, keys, _, _, outcome in events(p):
        idx = keys["context"], keys["code"]
        np.add.at(hits, idx, outcome)
        np.add.at(totals, idx, 1)
    ctx, code = np.indices(hits.shape)
    rates = {}
    for name, idx in features(ctx, code, ctx % 5).items():
        count = np.bincount(idx.ravel(), totals.ravel())
        yes = np.bincount(idx.ravel(), hits.ravel())
        rates[name] = (yes+1)/(count+2)
    rates["table"] = ((hits + 8*rates["context"][:, None])/(totals+8)).ravel()
    return rates


def evaluate(p, rates, stats):
    stats.start(p)
    n = len(p.ids)
    yes = np.tile(8*rates["code"], (n, 1))
    count = np.full_like(yes, 8)
    active = np.zeros(n)
    losses = {k:np.zeros(n) for k in ("full", *rates, "online_code", "oracle")}
    for rows, keys, net, rule, outcome in events(p):
        ix = rows, keys["code"]
        forecasts = {k:rates[k][index] for k, index in keys.items()}
        forecasts.update(full=net, online_code=yes[ix]/count[ix], oracle=rule)
        for k, value in forecasts.items():
            losses[k][rows] += (value-outcome)**2
        active[rows] += 1
        yes[ix] += outcome
        count[ix] += 1
    assert (active > 0).all()
    for name, loss in losses.items():
        stats.add(name, "day", DAY, dict(brier=loss/active, penalty=(loss-losses["full"])/active))


def reference_check(stats):
    def subset(rows):
        return {(int(r["seed"]), r["condition"], r["metric"]):float(r["mean"])
                for r in rows if r["condition"] in ("full", "table", "context")
                and r["metric"] in ("brier", "penalty")}
    with (OUT/"replay.csv").open(encoding="utf-8") as f:
        expected = subset(csv.DictReader(f))
    actual = subset(stats.stats)
    assert len(expected) == len(TEST)*6 and expected.keys() == actual.keys()
    for k in expected:
        np.testing.assert_allclose(actual[k], expected[k], atol=1e-15, rtol=0)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    n = 8 if pilot else 256
    rates = train(cohort(TRAIN, n))
    stats = Results()
    for seed in ([TRAIN] if pilot else TEST):
        evaluate(cohort(seed, n), rates, stats)
    if not pilot:
        if (OUT/"replay.csv").is_file():
            reference_check(stats)
        write("fair", stats.stats)
