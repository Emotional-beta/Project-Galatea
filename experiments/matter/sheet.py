"""Local assembly and static transport in a sheet of two-pole elements."""
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, csgraph
from scipy.sparse.linalg import spsolve

# +1 positive, -1 negative, -2 negative with a corner lock.
def stock(n):
    if n < 2 or n % 2:
        raise ValueError("use an even side length")
    return np.repeat(np.array([1, -1, -2], dtype=np.int8),
                     [n*n//2, n*n//4, n*n//4]).reshape(n, n)


@lru_cache(None)
def lattice(n):
    grid = np.arange(n*n, dtype=np.int32).reshape(n, n)
    a = np.r_[grid[:, :-1].ravel(), grid[:-1].ravel()]
    b = np.r_[grid[:, 1:].ravel(), grid[1:].ravel()]
    neighbours = np.full((n*n, 4), -1, np.int32)
    neighbours[grid[1:], 0] = grid[:-1]
    neighbours[grid[:-1], 1] = grid[1:]
    neighbours[grid[:, 1:], 2] = grid[:, :-1]
    neighbours[grid[:, :-1], 3] = grid[:, 1:]
    return a, b, neighbours


@njit(cache=True)
def _change(z, i, j, near):
    # The shared edge does not change. Count the other incident edges once.
    if (z[i] > 0) == (z[j] > 0):
        return 0
    delta = 0
    for p, other in ((i, j), (j, i)):
        for k in near[p]:
            if k >= 0 and k != other:
                delta += 1 if (z[p] > 0) == (z[k] > 0) else -1
    return delta


@njit(cache=True)
def _process(z, a, b, near, proposals, draws, limits):
    for t in range(proposals.shape[0]):
        for r in range(proposals.shape[1]):
            e = proposals[t, r]
            if e == -1:  # pinned contact in the follow-up
                continue
            i, j = a[e], b[e]
            delta = _change(z, i, j, near)
            if delta >= 0 or draws[t, r] < limits[t, -delta]:
                z[i], z[j] = z[j], z[i]
    return z


def process(raw, proposals, draws, schedule):
    n = raw.shape[0]
    t = np.asarray(schedule, float)
    if raw.shape != (n, n) or proposals.shape != draws.shape or len(t) != len(draws):
        raise ValueError("incompatible sheet, trial stream or cooling schedule")
    if (t < 0).any() or np.isnan(t).any():
        raise ValueError("invalid temperature")
    limits = np.zeros((len(t), 7))
    hot = t > 0
    limits[hot] = np.exp(-np.arange(7)[None, :] / t[hot, None])
    return _process(raw.flatten(), *lattice(n), proposals, draws, limits).reshape(n,n)


def prepare(n, seed, sweeps=96):
    rng = np.random.default_rng(seed)
    raw = rng.permutation(stock(n).ravel()).reshape(n, n)
    proposals = rng.integers(2*n*(n-1), size=(sweeps, n*n), dtype=np.int32)
    draws = rng.random(proposals.shape)
    return raw, proposals, draws


def schedules():
    return {"mixed": np.full(96, np.inf),
            "fast": np.r_[np.full(94, np.inf), 0., 0.],
            "slow": np.linspace(2., 0., 96)}


def series(n, seed):
    args = prepare(n, seed)
    sheets = {name: process(*args, temps) for name, temps in schedules().items()}
    rng = np.random.default_rng([seed, 2026])
    sheets["shuffle"] = rng.permutation(sheets["slow"].ravel()).reshape(n,n)
    return sheets


def contacts(sheet):
    h, v = sheet[:, :-1]*sheet[:, 1:] < 0, sheet[:-1]*sheet[1:] < 0
    return int(h.sum()+v.sum())


def conductance(sheet, weak=0.):
    """Top/bottom conductance. Neumann sides. Drop floating components."""
    n = len(sheet)
    if sheet.shape != (n, n) or n < 2:
        raise ValueError("expected square sheet")
    return network_conductance(sheet[:, :-1] * sheet[:, 1:] < 0,
                               sheet[:-1] * sheet[1:] < 0, weak)


def network_conductance(horizontal, vertical, weak=0.):
    """Unit conductance on occupied bars between the top and bottom electrodes."""
    if not 0 <= weak <= 1:
        raise ValueError("weak contact must be in [0,1]")
    h, w = horizontal.shape
    w += 1
    if h < 2 or vertical.shape != (h - 1, w):
        raise ValueError("inconsistent edge masks")
    nodes = np.arange(h*w, dtype=np.int32).reshape(h, w)
    a = np.r_[nodes[:, :-1].ravel(), nodes[:-1].ravel()]
    b = np.r_[nodes[:, 1:].ravel(), nodes[1:].ravel()]
    weights = np.where(np.r_[horizontal.ravel(), vertical.ravel()], 1., weak)
    adj = coo_matrix((weights, (a, b)), shape=(h*w, h*w)).tocsr()
    adj.eliminate_zeros()
    adj = adj + adj.T
    _, label = csgraph.connected_components(adj, directed=False)
    span = np.intersect1d(label[:w], label[-w:])
    if not span.size:
        return 0.
    interior = np.isin(label, span)
    interior[:w] = interior[-w:] = False
    lap = csgraph.laplacian(adj).tocsr()
    u = np.zeros(h*w)
    u[:w] = 1.
    if interior.any():
        u[interior] = spsolve(lap[interior][:, interior], -(lap @ u)[interior])
    # Only spanning components see both terminals. Omitted ones carry zero current.
    flux = lap @ u
    if abs(flux[-w:].sum()+flux[:w][np.isin(label[:w],span)].sum()) > 1e-7:
        raise ArithmeticError("terminal currents disagree")
    return float(-flux[-w:].sum())


def crystal(n, layout, seed=0):
    y, x = np.indices((n, n))
    z = np.where((x+y)%2, 1, -1).astype(np.int8)
    if layout == "strip":
        z[(z < 0) & (y < n//2)] = -2
    elif layout == "rows":
        z[(z < 0) & (y%2 == 0)] = -2
    elif layout == "random":
        z.flat[np.random.default_rng(seed).choice(np.flatnonzero(z<0), n*n//4,
                                                 replace=False)] = -2
    else:
        raise ValueError(layout)
    return z


def render(z):
    return ["".join({1:"+", -1:"-", -2:"x"}[int(x)] for x in row) for row in z]
