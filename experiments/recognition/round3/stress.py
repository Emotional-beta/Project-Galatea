"""Model mismatch with a frozen 64-component decoder and fixed prior."""
import people as ref
from people import np, QUESTIONS, PREFIXES, TAILS, PRIOR, PROFILES, D, P, write, simulate, fixed_design
from time import perf_counter


def data(seed, n=2048):
    rng = np.random.default_rng(seed)
    params = np.column_stack((rng.choice([4, 1000], n), rng.uniform(.3, .995, n), rng.uniform(.35, 1.85, n),
                              rng.uniform(-.5, .5, n), rng.uniform(-.3, .3, n)))
    return params, rng.random((n, 32)), rng.integers(len(QUESTIONS), size=(n, 32))


def unnormalized(params):
    def q(s):
        v = np.zeros(len(params))
        for j, event in enumerate(s):
            w = params[:, 1]
            v = np.where(len(s)-j <= params[:, 0], w*v+(1-w)*(1 if event == "+" else -1), 0.)
        return v

    def p(A, B, L, S):
        return .03+.94/(1+np.exp(-(params[:, 2]*(q(A)-q(B))+params[:, 3]*L+params[:, 4]*S)))

    def avg(s):
        return .5*(p(s, "", 1, 1)+p(s, "", 1, -1))

    x = np.column_stack([p(*item) for item in QUESTIONS])
    y = np.column_stack([avg(a+c)-avg(b+c) for a,b in PREFIXES for c in TAILS])
    return x, y


def variants(seed):
    original, u, random = data(seed)
    for name in ("off_grid", "six", "weak", "unnormalized"):
        params = original.copy()
        if name == "six":
            params[:, 0] = 6
        if name == "weak":
            params[:, 2] *= .125
        if name == "unnormalized":
            x, y = unnormalized(params)
        else:
            x, y = ref.interview(params), ref.outcomes(params)
        yield name, params, u, random, x, y


def dispersion():
    # Compare probability dispersion on the four earlier fixed queries.
    import sys
    sys.path.insert(0, str(ref.HERE.parent/"round2"))
    from metrics import a, SEL
    rows = []
    def record(source, seed, x):
        # Item orientation and last-tool bias are common within each swapped pair.
        z = x[:, ::2]-x[:, 1::2]
        rows.append(dict(model=source, seed=seed, mean_sd=x.std(0).mean(),
                         swapped_pair_rms=np.sqrt((z**2).mean())))
    for seed in a.TEST:
        record("original_garden", seed, a.batch(seed,"query")["X"][:, SEL])
    for seed in (39301, 39302):
        params, _, _ = data(seed)
        params[:, 2] *= .125
        pair = [(a.ASK[i][0], a.ASK[i][1], -1, 1) for i in SEL]
        for label, q in (("weak", params), ("weak_no_bias", params.copy())):
            if label == "weak_no_bias":
                q[:, 3:] = 0
            x = np.column_stack([ref.choose(q, *item) for item in pair])
            record(label, seed, x)
    return rows


def evaluate(seed):
    rows = []
    for name, params, u, random, x, y in variants(seed):
        base = np.mean((PRIOR-y)**2)
        local = np.mean((y.mean(0)-y)**2)
        for scheme, route, short in (("short", None, True), ("random", random, False),
                                      ("fixed", fixed_design(), False), ("adaptive", None, False)):
            m = simulate(x, u, route=route, short=short)
            post = m["post"]
            err = (post@D-y)**2
            z = post[:, 32:].sum(1)
            confident = (z>.9) | (z<.1)
            is_long = params[:, 0] > 6
            wrong = ((z>.9) & ~is_long) | ((z<.1) & is_long)
            assert np.isfinite(err).all()
            rows.append(dict(seed=seed, model=name, scheme=scheme, mse=err.mean(),
                             order_mse=err[:, 4:].mean(), prior=base, local=local,
                             vs_prior=1-err.mean()/base, vs_local=1-err.mean()/local,
                             prob_long=z.mean(), confident=confident.mean(),
                             confident_and_wrong=wrong.mean() if name != "six" else "",
                             mean_discount_error=abs(post@PROFILES[:, 1]-params[:, 1]).mean()))
        print(seed, name, flush=True)
    return rows


if __name__ == "__main__":
    t = perf_counter()
    write("dispersion", dispersion())
    out = []
    for seed in (39301, 39302):
        out.extend(evaluate(seed))
    write("stress", out)
    print(round(perf_counter()-t, 2), "s")

