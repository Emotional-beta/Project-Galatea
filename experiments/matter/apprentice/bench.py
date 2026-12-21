"""Two plates on the kiln lattice. Only lamp and touch are resident readings."""
import sys
from bisect import bisect_right
from dataclasses import dataclass
from operator import index
from pathlib import Path

import numpy as np

MATTER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MATTER / "kiln"), str(MATTER)]
from core import World
from samples import crystal, stiffness
from sheet import network_conductance


@dataclass(frozen=True)
class Result:
    lamp: int
    touch: int
    k: float
    g: float | None
    links: int
    residual: int


def prepare(n, cut, a, b, flip, seed, grain="rows"):
    """Choose each left edge colour before the optional lower plate reflection."""
    n, cut, a, b, flip = map(index, (n, cut, a, b, flip))
    if n < 6 or n % 2 or not 2 <= cut <= n - 2:
        raise ValueError("expected even n >= 6 and 2 <= cut <= n-2")
    if any(v not in (0, 1) for v in (a, b, flip)):
        raise ValueError("colours and flip must be binary")
    if grain not in ("rows", "shift", "band"):
        raise ValueError("unknown grain")
    grid = crystal(n, n)
    if grain == "shift":
        grid[grid != 1] = 5 - grid[grid != 1]
    elif grain == "band":
        grid[grid != 1] = 2
        upper = grid[:n//2]
        upper[upper != 1] = 3
    top, bottom = grid[:cut], grid[cut:]
    if (top[-1, 0] == 1) != a:
        top = top[:, ::-1]
    if (bottom[0, 0] == 1) != b:
        bottom = bottom[:, ::-1]
    if flip:
        bottom = bottom[:, ::-1]

    # Every interior neighbour pair on each checkerboard has opposite poles.
    bonds = np.ones((n, n, 2), dtype=np.int8)
    bonds[:, -1, 0] = 0
    bonds[[cut - 1, n - 1], :, 1] = 0
    return World(np.vstack((top, bottom)), seed, bonded=bonds)


def _lamp(w):
    """Search from the entire top electrode, stopping on first bottom contact."""
    n = w.width
    seen = bytearray(w.size)
    stack = list(range(n))
    bonds = memoryview(w.b)
    while stack:
        i = stack.pop()
        if seen[i]:
            continue
        if i >= w.size - n:
            return 1
        seen[i] = 1
        if bonds[2*i]:
            stack.append(i + 1)
        if i and bonds[2*i - 2]:
            stack.append(i - 1)
        if bonds[2*i + 1]:
            stack.append(i + n)
        if i >= n and bonds[2*(i - n) + 1]:
            stack.append(i - n)
    return 0


def run(n, cut, a, b, action, seed, *, grain="rows", detailed=False):
    """Apply each pulse per site along its row at ticks 0 and 24."""
    flip, row1, q1, row2, q2 = map(index, action)
    w = prepare(n, cut, a, b, flip, seed, grain)
    for row, q, duration in ((row1, q1, 24), (row2, q2, 72)):
        if not (0 <= row < w.height and 0 <= q <= 24):
            raise ValueError("invalid row or heat")
        if q:
            w.apply(np.arange(w.width) + row*w.width, q)
        w.step(duration)
    w.apply(np.arange(w.size), 0, clamp=True)
    w.step(32)
    w.check()
    k = float(stiffness(w))
    g = float(network_conductance(*w.adjacency())) if detailed else None
    return Result(_lamp(w), bisect_right((.06, .16, .25), k), k, g,
                  int(w.b.sum()), w.residual())
