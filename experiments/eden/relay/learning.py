"""003-C personal, site-specific estimates of the next observed lamp state."""
import math

import numpy as np
from numba import njit

MODELS = ('base', 'full', 'no_far', 'sigmoid', 'last', 'recent')
RATE = 0.1
WINDOW = 8
LIMIT = 96
PAGE = np.dtype([('tick', '<i4'), ('site', 'i1'), ('cues', 'i1'), ('outcome', 'i1')])


def empty(n):
    return dict(counts=np.zeros((n, 2, 8, 2), 'i4'), weights=np.zeros((n, 2, 4), 'f8'),
                recent=np.full((n, 2, 8, WINDOW), -1, 'i1'), pages=np.full((n, LIMIT), -1, PAGE))


@njit
def _answer(hist, w, recent, mask, out):
    size = hist[mask, 0] + hist[mask, 1]
    other = mask ^ 2
    out[0] = (1 + hist[:, 1].sum()) / (2 + hist.sum())
    out[1] = (1 + hist[mask, 1]) / (2 + size)
    out[2] = (1 + hist[mask, 1] + hist[other, 1]) / (2 + size + hist[other].sum())
    z = w[0]
    for bit in range(3):
        if mask & (1 << bit):
            z += w[bit+1]
    p = 1 / (1 + math.exp(-z))
    out[3] = p
    out[4] = recent[(size-1) % WINDOW] if size else 0.5
    length = min(size, WINDOW)
    out[5] = (1 + recent[:length].sum()) / (2 + length)
    return p


@njit
def _run(site, cues, outcome, split, begin, counts, weights, recent, pages, prob, learned):
    for r in range(len(counts)):
        head = counts[r].sum() % LIMIT
        for t in range(site.shape[1]):
            s, mask = site[r, t], cues[r, t]
            if s < 0:
                continue
            hist, w, ring = counts[r, s], weights[r, s], recent[r, s, mask]
            p = _answer(hist, w, ring, mask, prob[r, t])
            # The outcome aligned to t is observed only at t+1.
            if t+1 >= split:
                continue
            y = outcome[r, t]
            if y < 0:
                continue
            ring[hist[mask].sum() % WINDOW] = y
            hist[mask, y] += 1
            update = RATE * (y-p)
            w[0] += update
            for bit in range(3):
                if mask & (1 << bit):
                    w[bit+1] += update
            page = pages[r, head]
            page['tick'], page['site'] = begin+t, s
            page['cues'], page['outcome'] = mask, y
            head = (head+1) % LIMIT
            learned[r] += 1


def run(site, cues, outcome, split, initial=None, begin=0):
    """Forecast at each visible slot, learning only labels revealed before split."""
    n, steps = site.shape
    if cues.shape != site.shape or outcome.shape != site.shape or not 0 <= split <= steps:
        raise ValueError('Expected aligned streams and a split within the stream')
    if any(a.dtype.kind != 'i' or np.any((a < -1) | (a > maximum))
           for a, maximum in ((site, 1), (cues, 7), (outcome, 1))):
        raise ValueError('Invalid site, cue mask or binary outcome')
    if np.any((site < 0) != (cues < 0)) or np.any((site < 0) & (outcome >= 0)):
        raise ValueError('Only a visible site can supply cues and outcomes')
    state = empty(n)
    if initial is not None:
        for key, dest in state.items():
            source = initial[key]
            if source.shape != dest.shape or source.dtype != dest.dtype:
                raise ValueError(f'Invalid state field {key}')
            dest[:] = source
    prob = np.full((n, steps, len(MODELS)), -1, 'f4')
    learned = np.zeros(n, 'i4')
    _run(site, cues, outcome, split, begin, **state, prob=prob, learned=learned)
    return dict(prob=prob, learned=learned, models=np.array(MODELS)), state


@njit
def _grid(counts, weights, recent, out):
    for r in range(len(counts)):
        for s in range(2):
            for mask in range(8):
                _answer(counts[r, s], weights[r, s], recent[r, s, mask], mask, out[r, s, mask])


def predict(state):
    """Read all six probabilities for each person, site and three-bit mask."""
    counts = state['counts']
    out = np.empty((len(counts), 2, 8, len(MODELS)), 'f4')
    _grid(counts, state['weights'], state['recent'], out)
    return out
