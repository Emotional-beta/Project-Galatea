"""004-G. Independent paired-signal completion with a shared hidden layer per learner."""
import math

import numpy as np
from numba import njit


G, H, D = 7, 24, 14
WIDTH = 2*D + 1


def empty(seed, ids):
    n = len(ids)
    w = np.empty((n, H, WIDTH))
    for i, identity in enumerate(ids):
        rng = np.random.default_rng([404508, seed, int(identity)])
        w[i] = rng.normal(0, 1/math.sqrt(WIDTH), (H, WIDTH))
    return dict(w=w, v=np.zeros((n, D, H+1)), trace=np.zeros((n, D)),
                count=np.zeros((n, G), np.int64))


def step(state, x, seen, awake, extra_mask, rank=None):
    """Read all pairs, then learn from visible pairs and advance the trace in place."""
    w, v, trace, count = (state[key] for key in ("w", "v", "trace", "count"))
    n = len(w)
    if (w.shape != (n, H, WIDTH) or v.shape != (n, D, H+1)
            or trace.shape != (n, D) or count.shape != (n, G)
            or x.shape != (n, G, 2) or seen.shape != (n, G)
            or awake.shape != (n,) or extra_mask.shape != (G,)):
        raise ValueError("incompatible learner or observation shape")
    if rank is not None and rank.shape != (n, G, 4):
        raise ValueError("expected four hidden indices per reference pair")
    return _step(w, v, trace, count, x, seen, awake, extra_mask, rank)


@njit(cache=True, fastmath=False)
def _step(w, v, trace, count, x, seen, awake, extra_mask, rank):
    n = len(w)
    # Check the whole batch before writing any learner.
    for i in range(n):
        for g in range(G):
            for k in range(2):
                a = x[i, g, k]
                if not -1 <= a <= 1 or (a != 0 and not (awake[i] and seen[i, g])):
                    raise ValueError("invalid or hidden observation")
            if rank is not None:
                for k in range(4):
                    j = rank[i, g, k]
                    if not 0 <= j < H:
                        raise ValueError("hidden index out of range")
                    for b in range(k):
                        if rank[i, g, b] == j:
                            raise ValueError("duplicate hidden index")

    pred = np.empty((n, G, 2))
    dropped = np.empty_like(pred)
    activity = np.empty((n, G, H, 2))
    lesion = None if rank is None else np.empty((n, G, G, 2))
    inputs = np.empty(WIDTH)
    inputs[-1] = 1.
    h = np.empty((G, H))
    masked = np.empty((G, H))
    parts = np.empty(G)
    dw = np.empty((H, WIDTH))
    for i in range(n):
        for d in range(D):
            inputs[d] = x[i, d//2, d%2]
            inputs[D+d] = trace[i, d]

        # Sum only the retained terms so even roundoff cannot reveal a held-out pair.
        for j in range(H):
            for r in range(G):
                d = 2*r
                parts[r] = (w[i, j, d]*inputs[d] + w[i, j, d+1]*inputs[d+1]
                            + w[i, j, D+d]*inputs[D+d] + w[i, j, D+d+1]*inputs[D+d+1])
            for g in range(G):
                a = b = w[i, j, -1]
                for r in range(G):
                    if r != g:
                        a += parts[r]
                        if not extra_mask[r]:
                            b += parts[r]
                h[g, j] = math.tanh(a)
                masked[g, j] = math.tanh(b)

        for g in range(G):
            for k in range(2):
                row = v[i, 2*g+k]
                a = b = row[H]
                for j in range(H):
                    term = h[g, j]*row[j]
                    activity[i, g, j, k] = term
                    a += term
                    b += masked[g, j]*row[j]
                pred[i, g, k] = a
                dropped[i, g, k] = b
                if rank is not None:
                    for r in range(G):
                        value = a
                        for z in range(4):
                            value -= activity[i, g, rank[i, r, z], k]
                        lesion[i, g, r, k] = value

        dw.fill(0.)
        for g in range(G):
            if not (awake[i] and seen[i, g]):
                continue
            rate = .007/(1 + .0008*count[i, g])**.6
            d = 2*g
            e0 = rate*(inputs[d] - pred[i, g, 0])
            e1 = rate*(inputs[d+1] - pred[i, g, 1])
            v0, v1 = v[i, d], v[i, d+1]
            inputs[d] = inputs[d+1] = inputs[D+d] = inputs[D+d+1] = 0.
            for j in range(H):
                a = h[g, j]
                delta = (e0*v0[j] + e1*v1[j])*(1 - a*a)
                for p in range(WIDTH):
                    dw[j, p] += delta*inputs[p]
                v0[j] += e0*a
                v1[j] += e1*a
            v0[H] += e0
            v1[H] += e1
            inputs[d], inputs[d+1] = x[i, g, 0], x[i, g, 1]
            inputs[D+d], inputs[D+d+1] = trace[i, d], trace[i, d+1]
            count[i, g] += 1
        for j in range(H):
            for p in range(WIDTH):
                w[i, j, p] += dw[j, p]
        for d in range(D):
            trace[i, d] = .85*trace[i, d] + .15*inputs[d]
    return pred, dropped, activity, lesion
