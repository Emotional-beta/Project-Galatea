"""Equal-cost, finite-panel positive and negative controls."""
import argparse
from time import perf_counter
import people as p
from people import (np, TRIALS, PROFILES, P, D, PRIOR, SEEDS, QUESTIONS, write,
                    scores, simulate, fixed_design)


def stratified_boot(rng, repeats, count=2000):
    # Each of the 64 profiles has the same weight, no duplicated profile counts as new mechanism.
    return np.hstack([rng.integers(i*repeats, (i+1)*repeats, (count, repeats), dtype=np.int32)
                      for i in range(64)])


def ci(x, ix):
    return np.percentile(x[ix].mean(1), [2.5, 97.5]).tolist()


def permutation_donor(rng, n):
    # A uniformly chosen derangement of participant indices.
    while True:
        order = rng.permutation(n)
        if (order != np.arange(n)).all():
            return order


def run(seed, reps=32):
    ids = np.repeat(np.arange(64), reps)
    n = len(ids)
    rng = np.random.default_rng(seed)
    u = rng.random((n, TRIALS))
    key = dict(seed=seed, profiles=64, interviews=n)
    inputs = P[ids]
    prefix = (4, 8, 16, 32)
    def interview(route=None, **kw):
        return simulate(inputs, u, route, keep=prefix, **kw)
    methods = {
        "short_random": interview(rng.integers(64, size=u.shape)),
        "short_adaptive": interview(short=True),
        "random": interview(rng.integers(len(QUESTIONS), size=u.shape)),
        "fixed": interview(fixed_design()),
        "adaptive": interview()}
    donor = permutation_donor(rng, n)
    methods["swapped"] = interview(methods["adaptive"]["asked"][donor])
    # Each external donor is sampled independently from the known population.
    external = simulate(P[rng.integers(64, size=n)], rng.random(u.shape))
    methods["external"] = interview(external["asked"])
    truth = D[ids]
    base = np.mean((truth-PRIOR)**2, axis=1)
    floor = np.mean((truth-(D[ids%32]+D[32+ids%32])/2)**2, axis=1)
    np.testing.assert_allclose(floor.mean(), ((D[32:]-D[:32])**2).mean()/4)
    ix = stratified_boot(rng, reps)
    out, trajectory, items, checks, details = [], [], [], [], []
    metrics = {k:scores(v["post"], ids) for k,v in methods.items()}
    best = metrics["adaptive"]["mse"]
    for name, m in methods.items():
        vals = metrics[name]
        err = vals["mse"]
        if name.startswith("short"):
            np.testing.assert_allclose(m["post"][:, :32], m["post"][:, 32:], atol=1e-14)
            np.testing.assert_allclose(vals["window_accuracy"], .5)
        gap = err-best
        lo, hi = ci(gap, ix) if name != "swapped" else ("", "")
        out.append(dict(**key, model=name, base=base.mean(), short_floor=floor.mean(),
                        **{k:v.mean() for k,v in vals.items()},
                        reduction=1-err.mean()/base.mean(),
                        adaptive_gain=gap.mean(), gain_low=lo, gain_high=hi,
                        adaptive_relative=1-best.mean()/err.mean(),
                        long_questions=(m["asked"]>=64).sum(1).mean()))
        if name not in ("swapped",):
            lo, hi = ci(floor-err, ix)
            checks.append(dict(**key, model=name, floor_advantage=(floor-err).mean(),
                               low=lo, high=hi))
        for t, post in m["saved"].items():
            trajectory.append(dict(**key, model=name, budget=t,
                                   **{k:v.mean() for k,v in scores(post, ids).items()}))
        hist = np.bincount(m["asked"].ravel(), minlength=len(QUESTIONS))
        for j in np.flatnonzero(hist):
            A, B, last, side = QUESTIONS[j]
            items.append(dict(seed=seed, model=name, item=j, A=A, B=B, last=last, side=side,
                              count=hist[j], fraction=hist[j]/(n*TRIALS)))
        est = m["post"]@PROFILES
        d_hat = m["post"]@D
        for code in range(64):
            mask = ids == code
            details.append(dict(seed=seed, model=name, profile=code, window=PROFILES[code, 0],
                                discount=PROFILES[code, 1], beta=PROFILES[code, 2],
                                kappa=PROFILES[code, 3], side=PROFILES[code, 4],
                                estimated_discount=est[mask, 1].mean(), estimated_beta=est[mask, 2].mean(),
                                prob_long=m["post"][mask, 32:].sum(1).mean(),
                                **{k:v[mask].mean() for k,v in vals.items()},
                                **{f"D{j}":v for j, v in enumerate(D[code])},
                                **{f"hat{j}":v for j, v in enumerate(d_hat[mask].mean(0))}))
    # One matched pair differing only in horizon, selected by parameters before seeing answers.
    sample = []
    for name in ("short_adaptive", "adaptive", "fixed"):
        for code in (31, 63):
            i = code*reps
            post = np.full(64, 1/64)
            m = methods[name]
            for t, (item, answer) in enumerate(zip(m["asked"][i], m["answers"][i])):
                post *= P[:, item] if answer else 1-P[:, item]
                post /= post.sum()
                A, B, last, side = QUESTIONS[item]
                sample.append(dict(seed=seed, profile=code, method=name, step=t+1, item=item,
                                   A=A, B=B, last=last, side=side, choice="A" if answer else "B",
                                   prob_long=post[32:].sum(), true_first_D=D[code, 0],
                                   estimate_first_D=post@D[:, 0]))
            np.testing.assert_allclose(post, m["post"][i])
    return out, trajectory, items, checks, details, sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    t0 = perf_counter()
    if args.pilot:
        run(39200, 1)
        print("End-to-end single replicate, 64 profiles in", round(perf_counter()-t0, 3), "s")
    else:
        tables = [[] for _ in range(6)]
        for seed in SEEDS:
            for buf, rows in zip(tables, run(seed), strict=True):
                buf.extend(rows)
            print(seed, "complete", round(perf_counter()-t0, 2), "s", flush=True)
        for name, rows in zip(("scores", "budgets", "questions", "floor", "profiles", "sample"),
                              tables, strict=True):
            write(name, rows)

