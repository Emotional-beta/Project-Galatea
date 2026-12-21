"""PM02 exploratory one-step feedback interaction. Run python -B latent.py [--pilot]."""
import sys
from time import perf_counter

from common import (TRAIN, TEST, Results, SITE, apply, assert_matched, cohort, deepcopy,
                    delta, force, histories, net, np, scores, shifted, write)
from kernel import _hidden
from overwrite import average


def feedback(p, st, event):
    hand, area = st
    q = deepcopy(p)
    force(q, 4 if event else 1)
    base = SITE[area][0]
    assert (q.y.pos == (base if event else base + 1)).all()
    assert (q.y.obj[:, hand-1] == (base if event else -1)).all()
    assert (q.y.memory[:, hand, area, -1] == 2*event-1).all()
    # Read the post-update network in the pre-update world and personal context.
    return scores(net(p, q), *st), q.y.m


def measure(left, right, st, h, x, mode):
    sa, sb = scores(left, *st), scores(right, *st)
    np.testing.assert_array_equal(sa[0], sb[0])
    if mode == "matched":
        np.testing.assert_allclose(sa[1], sb[1], atol=1e-12, rtol=0)
    records = {"current": delta(sa, sb)}
    changes, matrices = [], []
    for event in (0, 1):
        a, ma = feedback(left, st, event)
        b, mb = feedback(right, st, event)
        records[event] = delta(a, b)
        changes.append(shifted(a, b))
        matrices.append(ma - mb)
    interaction = delta(changes[1], changes[0])
    du = left.y.u[:, :8] - right.y.u[:, :8]
    exact = .12 * x[:, :, None] * ((1-h*h)*du)[:, None, :]
    observed = matrices[1] - matrices[0]
    np.testing.assert_allclose(observed, exact, atol=1e-12, rtol=0)
    interaction["m_max"] = np.abs(observed).max((1, 2))
    interaction["m_error"] = np.abs(observed-exact).max((1, 2))
    records["interaction"] = interaction
    return records


def isolate(pair, background, st):
    hand, area = st
    left, right = (net(background, donor, "u") for donor in pair)
    memory = background.y.memory[:, hand]
    h = _hidden(background.y, memory)[:, area]
    x = np.column_stack((memory[:, area], np.ones(len(h))))
    shift = (h * (left.y.u[:, :8]-right.y.u[:, :8])).sum(1)
    matched, bias = deepcopy(right), deepcopy(left)
    matched.y.u[:, 8] = left.y.u[:, 8] + shift
    bias.y.u[:, 8] = right.y.u[:, 8] - shift
    np.testing.assert_allclose(scores(bias, *st)[1], scores(right, *st)[1], atol=1e-12, rtol=0)
    return {mode: measure(left, other, st, h, x, mode)
            for mode, other in (("original", right), ("matched", matched), ("bias", bias))}


def main(pilot):
    stats = Results()
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed, 8 if pilot else 256)
        stats.start(p)
        for condition in ("wood", "stone"):
            pair, st = histories(p, condition)
            for q in pair:
                apply(q, "MRRM", *st)
            assert_matched(*pair)
            views = [isolate(pair, q, st) for q in pair]
            for mode, records in views[0].items():
                for step in records:
                    stats.add(condition, mode, step, average([v[mode][step] for v in views]))
            print(seed, condition, round(perf_counter()-start, 2), flush=True)
    if not pilot:
        write("latent", stats.stats)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: latent.py [--pilot]")
    main(bool(sys.argv[1:]))
