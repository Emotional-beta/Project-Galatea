"""Skip inert intervals of a kiln World while preserving its proposal stream."""
from functools import lru_cache

import numpy as np

from core import _next


def can_sleep(w):
    """Sufficient condition for every local proposal to leave matter unchanged."""
    r = w.rules
    if r.barrier <= 0 or w.h.any():
        return False
    if not r.mobility or w.deg.all():
        return True

    free = w.deg == 0
    i, j = w.i[w.valid], w.j[w.valid]
    if np.any(free[i] & free[j]):
        return False  # even identical occupants exchange identities
    if r.pivots:
        # Either endpoint of an isolated dimer can anchor beside a free site.
        pair = (w.b[w.valid] != 0) & (w.deg[i] == 1) & (w.deg[j] == 1)
        anchors = np.zeros(w.size, dtype=bool)
        anchors[i[pair]] = anchors[j[pair]] = True
        if np.any((anchors[i] & free[j]) | (anchors[j] & free[i])):
            return False
    return True


def _apply(columns, state):
    result = 0
    while state:
        bit = state & -state
        result ^= columns[bit.bit_length() - 1]
        state ^= bit
    return result


@lru_cache(None)
def _power(k):
    """Images of the 32 basis vectors after 2**k forward calls to _next."""
    if k == 0:
        return tuple(_next(1 << i) for i in range(32))
    prev = _power(k - 1)
    return tuple(_apply(prev, col) for col in prev)


def advance(w, n):
    if int(n) != n or n < 0 or not can_sleep(w):
        return w.step(n)
    # Four proposals per site per tick, five words even for null proposals.
    words = int(n) * w.size * 20
    for k in range(words.bit_length()):
        if words & (1 << k):
            w.rng = _apply(_power(k), w.rng)
    w.tick += int(n)
    return w
