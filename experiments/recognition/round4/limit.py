"""A finite-cohort lower bound allowing arbitrary adaptive, conditionally independent interviews."""
from itertools import product
from score import write, GROUPS
from transfer import np, data, TEST


def angle_distance(p):
    # rho(p,q) = dot((sqrt(p),sqrt(1-p)),(sqrt(q),sqrt(1-q))).
    # Minimize over allowed questions by maximizing the absolute angle difference.
    theta = np.arcsin(np.sqrt(p))
    dist = np.zeros((len(p), len(p)))
    for z in theta.T:
        np.maximum(dist, abs(z[:, None]-z), out=dist)
    return np.cos(dist).clip(0, 1)


def pairs(n, mode):
    i, j = np.triu_indices(n, 1)
    if mode == "known_arm":
        use = i%3 == j%3
    elif mode == "known_birth":
        use = i//3 == j//3
    elif mode == "any":
        use = np.ones(len(i), bool)
    else:
        raise ValueError(mode)
    return i[use], j[use]


def bound(i, j, weights, n):
    # Matching is fixed for this support and loss. It may depend on the target labels.
    taken = np.zeros(n, bool)
    score, count = 0., 0
    for k in np.argsort(-weights, kind="stable"):
        u, v = i[k], j[k]
        if taken[u] or taken[v]:
            continue
        score += weights[k]
        count += 1
        taken[u] = taken[v] = True
        if 2*count == n:
            break
    return 2*score/n, count


def example():
    # Exhaust binary transcripts of a genuinely adaptive three-question policy.
    p = np.array([[.45, .53, .37],[.57, .49, .43]])
    records = []
    for bits in product((0,1), repeat=3):
        w = np.ones(2)
        for k, ans in enumerate(bits):
            q = 0 if not k else 1+bits[k-1]
            w *= p[:, q] if ans else 1-p[:, q]
        records.append(w)
    P, Q = np.array(records).T
    np.testing.assert_allclose([P.sum(),Q.sum()], 1.)
    r = np.sqrt(P*Q).sum()
    rho = angle_distance(p)[0,1]
    np.testing.assert_allclose(rho, min(np.sqrt(p.prod(0))+np.sqrt((1-p).prod(0))))
    assert r >= rho**3-1e-12
    risk = np.sum(.5*(P*Q)/(P+Q))  # Targets 0 and 1. Exact Bayes risk.
    assert risk >= .25*r*r-1e-12 >= .25*rho**6-2e-12
    print("Example", rho, r, risk, .25*rho**6)


def study(seed, prior):
    x, Y = data([seed])
    x2, Z = data([seed], "independent")
    np.testing.assert_array_equal(x,x2)
    n = len(Y)
    rho = angle_distance(x)
    for kind in ("eight","recent"):
        sl = GROUPS[kind]
        y, z = Y[:,sl], Z[:,sl]
        avg = (y+z)/2
        replay = np.mean((y-z)**2)/4
        reference = np.mean(((y-prior[sl])**2+(z-prior[sl])**2)/2)
        np.testing.assert_allclose(replay+np.mean((avg-prior[sl])**2), reference)
        for mode in ("known_arm","known_birth","any"):
            i,j = pairs(n,mode)
            gap = np.mean((avg[i]-avg[j])**2, axis=1)/4
            for budget in (0,8,32,128):
                val, count = bound(i,j,gap*rho[i,j]**(2*budget),n)
                assert count == (n//3 if mode == "known_birth" else n//2)
                assert 0 <= val <= reference-replay+1e-12
                yield dict(seed=seed, target=kind, restriction=mode, answers=budget, pairs=count,
                           reference=reference, future=replay, finite_answers=val, lower=val+replay,
                           min_fraction=(val+replay)/reference)


if __name__ == "__main__":
    example()
    import sys
    if "--pilot" not in sys.argv:
        from transfer import a
        prior = data(a.TRAIN)[1].mean(0)
        write("limit", [r for s in TEST for r in study(s,prior)])

