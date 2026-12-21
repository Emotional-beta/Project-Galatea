"""003-B personal online predictors of the next local window observation."""
import numpy as np
from numba import njit

MODELS = ('scene', 'motion', 'action', 'position', 'softmax')
# Each level extends the mixed-radix key of the preceding level.
SIZES = np.cumprod([9, 7, 21, 9])
OFFSETS = np.r_[0, SIZES.cumsum()[:-1]]
FEATURES = 1 + 9 + 7 + 21 + 9
RATE = 0.05


@njit
def _motion(before, now):
    dx = now[0] + now[3] - before[0] - before[3]
    dz = now[4] - now[1] - before[4] + before[1]
    if dx == 0 and dz == 0:
        return 0
    if abs(dx) + abs(dz) != 1:
        return 5
    if dx:
        return 1 if dx < 0 else 2
    return 3 if dz < 0 else 4


@njit
def _person(view, act, split, limit, counts, weights, target, prob):
    keys = np.empty(4, np.int32)
    features = np.empty(5, np.int32)
    learned = 0
    for t in range(len(view)):
        row = view[t]
        motion = 6  # no previous uninterrupted view of this appearance
        if t and view[t-1, 2] >= 0:
            # Only now can we score the previous forecast. Its inputs are
            # still in keys and features, before building the current ones.
            if row[1] < 0:
                y = -2
            elif row[2] != view[t-1, 2]:
                y = 6
            else:
                motion = _motion(view[t-1], row)
                y = motion
            target[t-1] = y
            if y >= 0 and t < split and learned < limit:
                for k in keys:
                    counts[k, y] += 1
                for f in features:
                    for j in range(7):
                        weights[f, j] += RATE * (int(y == j) - prob[t-1, 4, j])
                learned += 1
        if row[2] < 0:
            continue

        x, depth, _, dx, distance = row
        scene = 3 * (distance - depth - 1) + dx + x + 1
        own = 3 * depth + x + 1
        action = 20 if not t or act[t-1] == 13 else int(act[t-1])
        keys[0] = scene
        keys[1] = scene * 7 + motion
        keys[2] = keys[1] * 21 + action
        keys[3] = keys[2] * 9 + own
        for level in range(4):
            keys[level] += OFFSETS[level]
            hist = counts[keys[level]]
            mass = 1 if level == 0 else 4
            total = mass + hist.sum()
            for j in range(7):
                prior = 1/7 if level == 0 else prob[t, level-1, j]
                prob[t, level, j] = (hist[j] + mass * prior) / total

        features[:] = (0, 1 + scene, 10 + motion, 17 + action, 38 + own)
        logits = np.zeros(7)
        for f in features:
            logits += weights[f]
        scores = np.exp(logits - logits.max())
        prob[t, 4] = scores / scores.sum()
    if len(view) and view[-1, 2] >= 0:
        target[-1] = -2
    return learned


def evaluate(view, act, split=2016, initial=None, learn_limit=None):
    """Train on outcomes observed before split. Return (log, sparse state).

    Each call starts a fresh observation stream. initial supplies parameters
    in the same resident order, without carrying the preceding stream's view.
    """
    n, steps = act.shape
    if view.shape != (n, steps, 5) or not 0 <= split <= steps:
        raise ValueError('Expected five view fields per action and a split within the stream')
    if np.any((act < 0) | (act >= 20)):
        raise ValueError('Expected local action codes 0..19')
    x, z, mark, dx, depth = np.moveaxis(view, -1, 0)
    if np.any((mark >= 0) & ((abs(x) > 1) | (z < 0) | (z > 2) | (act == 13)
                            | (abs(dx+x) > 1) | (depth-z < 1) | (depth-z > 3))):
        raise ValueError('Visible observations must lie within both windows')
    limit = np.full(n, split) if learn_limit is None else np.asarray(learn_limit)
    if limit.shape != (n,) or limit.dtype.kind not in 'iu' or np.any(limit < 0):
        raise ValueError('Expected a nonnegative integer learning limit per resident')
    weights = np.zeros((n, FEATURES, 7)) if initial is None else initial['weights'].copy()
    if weights.shape != (n, FEATURES, 7):
        raise ValueError('Expected one saved predictor per resident')
    target = np.full((n, steps), -1, 'i1')
    prob = np.zeros((n, steps, 5, 7), 'f4')
    learned = np.zeros(n, 'i4')
    offsets = np.zeros(n+1, 'i4')
    keys, counts = [], []
    # Reuse a single dense working table. Only encountered contexts persist.
    table = np.zeros((int(SIZES.sum()), 7), 'i4')
    for r in range(n):
        if initial is not None:
            start, stop = initial['offsets'][r:r+2]
            table[initial['keys'][start:stop]] = initial['counts'][start:stop]
        learned[r] = _person(view[r], act[r], split, int(limit[r]), table,
                             weights[r], target[r], prob[r])
        used = np.flatnonzero(table.any(axis=1)).astype('i4')
        keys.append(used)
        counts.append(table[used])
        offsets[r+1] = offsets[r] + len(used)
        table[used] = 0
    censored = np.zeros((n, steps), bool)
    if steps:
        censored[:, -1] = mark[:, -1] >= 0
    log = dict(target=target, prob=prob, models=np.array(MODELS), censored=censored, learned=learned)
    state = dict(weights=weights, offsets=offsets, keys=np.concatenate(keys),
                 counts=np.concatenate(counts))
    return log, state
