"""Post-result linear measurement-error diagnostic. Run after recognize.py."""
import sys
sys.dont_write_bytecode = True
import recognize as r
from recognize import np


def inputs(seed):
    base = r.RAW.parent/"birth" if seed in r.LAST else r.EDEN/"leisure/results/natural"
    data = []
    for arm in r.ARMS:
        tag = f"{arm}-{seed}.npz"
        p = r.Meadow.load(base/("end86-"+tag))
        q = r.Meadow.load(r.RAW/("end100-"+tag))
        np.testing.assert_array_equal(p.ids, q.ids)
        def pair(state, prefix="", tail=""):
            return np.column_stack([r.probe(state, prefix+s+tail) for s in "+-"])
        def difference(tail):
            a, b = pair(q, "++-", tail).T
            return a-b
        data.append(dict(short86=pair(p), repeat86=pair(p, "++-"), short100=pair(q),
                         D=difference(""), washed=difference("+-+-")))
    return {k: np.concatenate([x[k] for x in data]) for k in data[0]}


def design(p, budget):
    # E[XX'] = E[X]E[X]' + diagonal binomial variance for each reset panel.
    X = np.column_stack((np.ones(len(p)), p))
    variance = np.zeros_like(X)
    if budget:
        variance[:, 1:] = p*(1-p)/(budget//2)
    return X, variance


def evaluate(train, test, feature, target, n):
    X, V = design(train[feature], n)
    y = train[target]
    beta = np.linalg.solve(X.T@X + np.diag(V.sum(axis=0)), X.T@y)
    corners = np.array([[1, i, j] for i in (0, 1) for j in (0, 1)])
    Q, W = design(test[feature], n)
    truth = test[target]
    base = np.mean((truth-y.mean())**2)
    error = np.mean((Q@beta-truth)**2 + W@(beta**2))
    return dict(feature=feature, target=target, answers=n or "exact", base=base, mse=error,
                gain=base-error, relative=1-error/base, max_abs=max(abs(corners@beta)))


if __name__ == "__main__":
    tr = r.join([inputs(s) for s in r.TRAIN])
    rows = []
    for label, seeds in (("five", r.TEST), ("26606", r.LAST)):
        te = r.join([inputs(s) for s in seeds])
        for target in ("D", "washed"):
            for feature in ("short86", "repeat86", "short100"):
                for n in (32, 128, 0):
                    rows.append(dict(group=label, **evaluate(tr, te, feature, target, n)))
    r.dump("diagnostic", rows)

