"""Run python -B repair.py [--pilot] from this directory."""
import csv
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import people as p
import stress
from people import np

ROUTE = p.fixed_design()
WINDOWS = (4, 6, 1000)
WAYS = ("regular", "weak", "unnormalized")
GROUPS = ("off_grid", "six", "weak", "unnormalized", "mix", "eight")


def model(theta, way):
    if way == "unnormalized":
        return stress.unnormalized(theta)
    theta = theta.copy()
    if way == "weak":
        theta[:, 2] *= .125
    return p.interview(theta), p.outcomes(theta)


def candidates():
    probabilities, labels = [], []
    for way in WAYS:
        for window in WINDOWS:
            theta = p.PROFILES[:32].copy()
            theta[:, 0] = window
            x, y = model(theta, way)
            probabilities.append(x[:, ROUTE])
            labels.append(y)
    return np.vstack(probabilities), np.vstack(labels)


P, D = candidates()
assert len(ROUTE) == 32 and P.shape == (288, 32)
np.testing.assert_array_equal(D.reshape(9,32,8)[[0,2]].reshape(64,8), p.D)


def sample(seed, group, stage, size):
    key = [seed, GROUPS.index(group), stage]
    theta, u, _ = stress.data(key, size)
    if group in ("six", "eight"):
        theta[:, 0] = 6 if group == "six" else 8
    elif group == "mix":
        theta[:, 0] = np.random.default_rng(key+[1]).choice(WINDOWS, size)
    x, y = model(theta, group)
    answers = u < x[:, ROUTE]
    if stage == 1 and group == "eight":
        other = theta.copy()
        other[:, 0] = 1000
        np.testing.assert_array_equal(x, p.interview(other))
        twin = p.outcomes(other)
    else:
        twin = None
    if stage == 1:
        check = p.simulate(x[:8], u[:8], route=ROUTE)
        np.testing.assert_array_equal(check["answers"], answers[:8])
        expected = check["post"]@p.D
        np.testing.assert_allclose(expected, decode(likelihood(answers[:8]), prior([0,2]))[0], atol=1e-14)
    return answers, y, theta[:,0], twin


def likelihood(answers):
    logl = answers@np.log(P.T) + (~answers)@np.log1p(-P.T)
    return np.exp(logl-logl.max(1, keepdims=True))


def prior(indices):
    weights = np.zeros(9)
    weights[indices] = 1/len(indices)
    return weights


def estimate(answers):
    marginal = likelihood(answers).reshape(len(answers),9,32).mean(2)
    w = np.full(9,1/9)
    for _ in range(100):
        joint = marginal*w
        new = (joint/joint.sum(1, keepdims=True)).sum(0)+.5
        w = new/new.sum()
    return w


def decode(like, weights):
    post = like*np.repeat(weights,32)
    post /= post.sum(1,keepdims=True)
    windows = post.reshape(len(post),3,3,32).sum((1,3))
    return post@D, windows[:,1]


def auc_ci(score, target, ix):
    # Exact tied-rank AUC, retaining repeated observations in each bootstrap.
    _, bins = np.unique(score, return_inverse=True)
    def auc(rows):
        pos = np.bincount(bins[rows], weights=target[rows], minlength=bins.max()+1)
        neg = np.bincount(bins[rows], weights=~target[rows], minlength=len(pos))
        return (np.cumsum(neg)-.5*neg)@pos/(pos.sum()*neg.sum())
    point = auc(np.arange(len(score)))
    brute = score[target,None]-score[None,~target]
    np.testing.assert_allclose(point, (brute>0).mean()+.5*(brute==0).mean())
    lo, hi = np.percentile([auc(r) for r in ix], [2.5,97.5])
    return dict(auc=point, auc_low=lo, auc_high=hi)


def interval(x, ix):
    return np.percentile(x[ix].mean(1), [2.5,97.5])


def evaluate(seed, group, pilot, tables):
    dev, lab, _, _ = sample(seed, group, 0, 32 if pilot else 512)
    w = estimate(dev)
    ans, truth, horizon, twin = sample(seed, group, 1, 32 if pilot else 1536)
    key = dict(seed=seed, group=group)
    ix = np.random.default_rng([seed, GROUPS.index(group), 2]).integers(
        len(ans), size=(50 if pilot else 2000,len(ans)), dtype=np.int32)
    tables["weights"].append(dict(**key, six=w[1::3].sum(), **{
        f"{way}_{window}":w[i*3+j] for i, way in enumerate(WAYS) for j,window in enumerate(WINDOWS)}))
    methods = dict(old=prior([0,2]), three=prior([0,1,2]), wide=prior(list(range(9))), calibrated=w)
    if group == "six":
        methods["known_six"] = prior([1])
    means = dict(prior_mean=p.PRIOR, wide_mean=D.mean(0), calibrated_mean=w@D.reshape(9,32,8).mean(1),
                 labeled_mean=lab.mean(0))
    like = likelihood(ans)
    predictions = dict(means)
    for name, weights in methods.items():
        pred, prob = decode(like, weights)
        predictions[name] = pred
        if group == "mix":
            six = horizon==6
            brier = (prob-six)**2
            gain = (six-1/3)**2-brier
            lo, hi = interval(gain, ix)
            tables["classification"].append(dict(**key, method=name, frequency=six.mean(),
                **auc_ci(prob,six,ix), brier=brier.mean(), constant=((six-1/3)**2).mean(),
                gain=gain.mean(), gain_low=lo, gain_high=hi))
    errors = {k: ((z-truth)**2).mean(1) for k,z in predictions.items()}
    for name, e in errors.items():
        lo, hi = interval(e, ix)
        row = dict(**key, method=name, mse=e.mean(), low=lo, high=hi,
                   order_mse=((predictions[name][...,4:]-truth[:,4:])**2).mean(),
                   relative=1-e.mean()/errors["labeled_mean"].mean())
        for suffix, diff in (("vs_labeled",errors["labeled_mean"]-e),
                             ("calibrated_advantage", e-errors["calibrated"])):
            row[suffix] = diff.mean()
            row[suffix+"_low"], row[suffix+"_high"] = interval(diff,ix)
        tables["scores"].append(row)
    if twin is not None:
        floor = ((truth-twin)**2).mean(1)/4
        pred = predictions["calibrated"]
        risk = (((truth-pred)**2+(twin-pred)**2)/2).mean(1)
        np.testing.assert_allclose(floor+(((truth+twin)/2-pred)**2).mean(1),risk,atol=1e-15)
        lo,hi = interval(floor,ix)
        tables["twins"].append(dict(**key, floor=floor.mean(), low=lo, high=hi,
                                    calibrated_pair_mse=risk.mean()))


if __name__ == "__main__":
    assert __debug__
    pilot = "--pilot" in sys.argv
    start = perf_counter()
    tables = {k:[] for k in ("weights","scores","classification","twins")}
    for seed in ((39720,) if pilot else (39721,39722)):
        for group in GROUPS:
            evaluate(seed, group, pilot, tables)
        print(seed, round(perf_counter()-start,2), "s cumulative", flush=True)
    if not pilot:
        for name, rows in tables.items():
            with (HERE/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
