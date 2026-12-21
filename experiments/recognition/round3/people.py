"""A controlled identifiability experiment with eight contact opportunities per answer."""
import csv
from itertools import product
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
PROFILES = np.array(list(product((4, 1000), (.4, .65, .85, .98), (.6, 1.6),
                                 (-.35, .35), (-.2, .2))))
PREFIXES = (("++++++++", "--------"), ("++++----", "----++++"))
TAILS = ("+-+-", "-+-+", "++--", "--++")
TRIALS = 32
SEEDS = (39201, 39202)


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def histories(length):
    return ["".join(c) for c in product("-+", repeat=length)]


def candidates():
    rng = np.random.default_rng(39199)
    # L encodes the most recently touched tool; only within-tool order enters Q.
    def items(n):
        return list(product(histories(n), histories(8-n), (-1, 1) if n < 8 else (1,), (-1, 1)))
    short = items(4)
    probes = [(a, "", 1, side) for a in PREFIXES[1] for side in (-1, 1)]
    long = [q for q in items(6)+items(8) if q not in probes]
    take = lambda bank: [bank[i] for i in rng.choice(len(bank), 64, replace=False)]
    return take(short)+take(long)+probes


QUESTIONS = candidates()


def evidence(params, s):
    if not s:
        return np.zeros(len(params))
    k = np.arange(len(s)-1, -1, -1)[None, :]
    w = params[:, 1:2]**k * (k < params[:, :1])
    z = np.array([1 if c == "+" else -1 for c in s])
    return (w@z)/w.sum(1)


def choose(params, a, b, last, side):
    logit = (params[:, 2]*(evidence(params, a)-evidence(params, b))
             + params[:, 3]*last + params[:, 4]*side)
    return .03 + .94/(1+np.exp(-logit))


def interview(params):
    return np.column_stack([choose(params, *item) for item in QUESTIONS])


def outcomes(params):
    def read(s):
        return (choose(params, s, "", 1, -1)+choose(params, s, "", 1, 1))/2
    return np.column_stack([read(a+tail)-read(b+tail) for a, b in PREFIXES for tail in TAILS])


P = interview(PROFILES)
D = outcomes(PROFILES)
PRIOR = D.mean(0)
assert np.array_equal(P[:32, :64], P[32:, :64])
assert np.all(D[:32] == 0) and np.isfinite(D).all()
assert all(len(a)+len(b) == 8 for a, b, _, _ in QUESTIONS)
assert len(set(QUESTIONS)) == len(QUESTIONS) == 132


def fixed_design(p=P, d=D, length=TRIALS):
    # Greedy fixed interview. Rank-one updates of the linear residual covariance.
    raw = np.column_stack((d, p))
    z = raw-raw.mean(0)
    cov = z.T@z/len(raw)
    noise = np.mean(p*(1-p), axis=0)
    q0, result = d.shape[1], []
    for _ in range(length):
        denom = np.diag(cov)[q0:]+noise
        score = np.mean(cov[:q0, q0:]**2, axis=0)/denom
        item = int(np.argmax(score.round(15)))
        result.append(item)
        v = cov[:, q0+item]
        cov -= np.outer(v, v)/denom[item]
    return np.array(result)


def adaptive_choice(post, p, d):
    # Expected one-step reduction of posterior squared error for the D vector.
    mean = post@p
    dmean = post@d
    s = np.zeros_like(mean)
    for j in range(d.shape[1]):
        cov = (post*d[:, j])@p - dmean[:, j:j+1]*mean
        s += cov*cov
    score = (s/d.shape[1])/(mean*(1-mean))
    return np.argmax(score.round(15), axis=1)


def simulate(true_p, uniforms, route=None, short=False, p=P, d=D, keep=()):
    n, steps = uniforms.shape
    posterior = np.full((n, len(p)), 1/len(p))
    asked = np.empty((n, steps), int)
    answers = np.empty((n, steps), bool)
    if route is not None:
        route = np.broadcast_to(route, (n, steps))
    saved = {}
    for t in range(steps):
        j = (adaptive_choice(posterior, p[:, :64] if short else p, d)
             if route is None else route[:, t])
        asked[:, t] = j
        hit = uniforms[:, t] < true_p[np.arange(n), j]
        answers[:, t] = hit
        likelihood = p[:, j].T
        posterior *= np.where(hit[:, None], likelihood, 1-likelihood)
        posterior /= posterior.sum(1, keepdims=True)
        if t+1 in keep:
            saved[t+1] = posterior.copy()
    return dict(post=posterior, asked=asked, answers=answers, saved=saved)


def accuracy(post, truth):
    # Each tie receives fractional credit, independently of ordering.
    tied = np.isclose(post, post.max(1, keepdims=True), rtol=0, atol=1e-13)
    return tied[np.arange(len(truth)), truth] / tied.sum(1)


def paired_error(post, y):
    return ((post@D-y)**2).mean(1)


def scores(post, ids):
    truth = PROFILES[ids]
    y = D[ids]
    pred = post@D
    err = (pred-y)**2
    cls = np.column_stack((post[:, :32].sum(1), post[:, 32:].sum(1)))
    estimate = post@PROFILES
    return dict(mse=err.mean(1), early_mse=err[:, :4].mean(1), order_mse=err[:, 4:].mean(1),
                window_accuracy=accuracy(cls, ids//32), type_accuracy=accuracy(post, ids),
                window_brier=(cls[:, 1]-ids//32)**2,
                lambda_mae=abs(estimate[:, 1]-truth[:, 1]),
                beta_mae=abs(estimate[:, 2]-truth[:, 2]))


def pilot():
    assert np.allclose(PRIOR, D[32:].mean(0)*.5)
    np.testing.assert_allclose(np.mean((D-(D[:32]+D[32:])[np.arange(64)%32]/2)**2),
                               np.mean((D[32:]-D[:32])**2)/4)
    # Scalar recurrence independent of the matrix formula.
    for i in (0, 12, 32, 47, 63):
        window, discount, _, _, _ = PROFILES[i]
        for seq in ("+--+-++-", "++------++++", "-----", "+"):
            s, mass = 0., 0.
            for c in seq[-int(window):]:
                s = discount*s+(1 if c == "+" else -1)
                mass = discount*mass+1
            assert abs(s/mass-evidence(PROFILES, seq)[i]) < 1e-12
    rng = np.random.default_rng(39200)
    u = rng.random((12, TRIALS))
    post = simulate(P[:12], u, short=True)["post"]
    np.testing.assert_allclose(post[:, :32], post[:, 32:], atol=1e-14)
    flat = np.full_like(P, .5)
    np.testing.assert_allclose(simulate(flat[:12], u, p=flat)["post"], 1/64)
    # Check optimal one-step selection by separate posteriors for yes and no.
    for w in (post[0], post[1]):
        direct = []
        for prob in P.T:
            mse = 0.
            for term in (prob, 1-prob):
                weights = w*term
                mu = (weights@D)/weights.sum()
                mse += weights@np.mean((D-mu)**2, axis=1)
            direct.append(mse)
        best = adaptive_choice(w[None], P, D)[0]
        assert direct[best]-min(direct) < 2e-14
    print("12-person pilot passed. Evidence, alias, uninformative null, Bayesian selection.")


if __name__ == "__main__":
    pilot()

