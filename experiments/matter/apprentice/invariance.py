"""Infer which simultaneous changes preserve an observed distribution."""
from functools import lru_cache
import numpy as np


def bits(row):
    value = 0
    for bit in row:
        if bit not in (0, 1):
            raise ValueError('expected binary observations')
        value = 2 * value + int(bit)
    return value


@lru_cache(None)
def groups(width):
    """Enumerate subgroups by adjoining each possible binary transformation."""
    if not 1 <= width <= 4:
        raise ValueError('expected one to four signals')
    known = {(0,)}
    for delta in range(1, 2**width):
        extended = {tuple(sorted(set(g) | {h ^ delta for h in g})) for g in known}
        known.update(extended)
    return tuple(sorted(known, key=lambda g: (len(g), g)))


@lru_cache(None)
def orbits(width):
    return tuple(tuple(min(x ^ delta for delta in g) for x in range(2**width))
                 for g in groups(width))


def rising(n, concentration):
    return np.r_[0., np.cumsum(np.log(np.arange(n) + concentration))]


class GroupModel:
    """Shared posterior over transformations, distinct outcome counts per context."""
    def __init__(self, x, y, levels, contexts=None):
        if not len(x) or len(x) != len(y) or levels < 2:
            raise ValueError('expected paired inputs and categorical outcomes')
        self.width = len(x[0])
        if any(len(row) != self.width for row in x):
            raise ValueError('mixed input widths')
        self.options = groups(self.width)
        self.table = np.asarray(orbits(self.width), dtype=int)
        if contexts is None:
            contexts = [None] * len(x)
        if len(contexts) != len(x):
            raise ValueError('unpaired contexts')
        self.contexts = {k: i for i,k in enumerate(dict.fromkeys(contexts))}
        encoded = np.array([bits(row) for row in x])
        condition = np.array([self.contexts[k] for k in contexts])
        outcomes = np.asarray(y, dtype=int)
        if np.any(outcomes<0) or np.any(outcomes>=levels):
            raise ValueError('outcome outside observation scale')
        self.levels = levels
        batch = np.arange(len(self.options))[:,None]
        self.counts = np.zeros((len(self.options), len(self.contexts), 2**self.width, levels), dtype=int)
        np.add.at(self.counts, (batch, condition, self.table[:,encoded], outcomes), 1)
        # Integrate the likelihood of the observed sequence, not an unordered histogram.
        lp = rising(len(x), 1/levels)[self.counts].sum(axis=3)
        lp -= rising(len(x), 1.)[self.counts.sum(axis=3)]
        score = lp.sum(axis=(1,2))
        self.log_evidence = score
        weights = np.exp(score - score.max())
        self.weights = weights / weights.sum()
        best = int(np.argmax(self.weights))
        self.best = self.options[best]
        self.best_mass = float(self.weights[best])

    def column(self, row):
        if len(row) != self.width:
            raise ValueError('different input width')
        return self.table[:, bits(row)]

    def dist(self, row, context=None):
        col = self.column(row)
        if context not in self.contexts:
            return np.full(self.levels, 1/self.levels)
        seen = self.counts[np.arange(len(col)), self.contexts[context], col]
        return self.weights @ ((seen + 1/self.levels)/(1 + seen.sum(axis=1, keepdims=True)))

    def overlap(self, left, right):
        return float(self.weights[self.column(left) == self.column(right)].sum())
