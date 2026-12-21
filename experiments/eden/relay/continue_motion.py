"""Continue the frozen-source 003-B motion learner across observation tapes."""
from pathlib import Path
import sys

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'response'))
from forecast import OFFSETS, RATE, SIZES, _motion


@njit
def _update(view, act, start, counts, weights):
    """Score the pending slot first. Earlier context was already learned in B."""
    learned = 0
    for t in range(start, len(view)-1):
        x, z, shape, dx, distance = view[t]
        following = view[t+1]
        if shape < 0 or following[1] < 0:
            continue
        y = _motion(view[t], following) if following[2] == shape else 6
        motion = _motion(view[t-1], view[t]) if t and view[t-1, 2] == shape else 6
        action = 20 if not t or act[t-1] == 13 else int(act[t-1])
        scene = 3*(distance-z-1) + dx+x+1
        own = 3*z+x+1
        key = scene
        counts[key, y] += 1
        for level, radix, code in ((1, 7, motion), (2, 21, action), (3, 9, own)):
            key = key*radix + code
            counts[OFFSETS[level]+key, y] += 1
        # Preserve B's summation order and float32 probability before SGD.
        features = (0, 1+scene, 10+motion, 17+action, 38+own)
        logits = np.zeros(7)
        for f in features:
            logits += weights[f]
        scores = np.exp(logits-logits.max())
        prob = (scores/scores.sum()).astype(np.float32)
        for f in features:
            for j in range(7):
                weights[f, j] += RATE * (int(y == j)-prob[j])
        learned += 1
    return learned


def advance(network, view, act, begin):
    """Return a new network for a contiguous segment in unchanged ID order."""
    n, steps = act.shape
    if begin != network['tick'] or n != len(network['ids']) or view.shape != (n, steps, 5):
        raise ValueError('Expected the next observation segment for the saved cohort')
    tail = network['tail_view']
    np.testing.assert_array_equal(network['pending'], tail[:, -1, 2] >= 0)
    x, z, mark, dx, depth = np.moveaxis(view, -1, 0)
    if np.any((act < 0) | (act >= 20)) or np.any((mark >= 0) & (
            (abs(x) > 1) | (z < 0) | (z > 2) | (act == 13)
            | (abs(dx+x) > 1) | (depth-z < 1) | (depth-z > 3))):
        raise ValueError('Invalid B window or action code')
    views = np.concatenate((tail, view), axis=1)
    actions = np.concatenate((network['tail_act'], act), axis=1)
    weights, learned = network['weights'].copy(), network['learned'].copy()
    old, keys, counts = network['offsets'], network['keys'], network['counts']
    table = np.zeros((int(SIZES.sum()), 7), 'i4')
    offsets = np.zeros_like(old)
    indices, histories = [], []
    for r in range(n):
        part = slice(old[r], old[r+1])
        table[keys[part]] = counts[part]
        learned[r] += _update(views[r], actions[r], tail.shape[1]-1, table, weights[r])
        used = np.flatnonzero(table.any(axis=1)).astype('i4')
        indices.append(used)
        histories.append(table[used])
        offsets[r+1] = offsets[r]+len(used)
        table[used] = 0
    return dict(ids=network['ids'].copy(), tick=begin+steps, learned=learned, weights=weights,
                offsets=offsets, keys=np.concatenate(indices), counts=np.concatenate(histories),
                pending=views[:, -1, 2] >= 0, tail_view=views[:, -2:].copy(),
                tail_act=actions[:, -2:].copy())
