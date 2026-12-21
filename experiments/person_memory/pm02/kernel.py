"""PM02. Import study first to make the original Days modules available."""
from copy import deepcopy

import numpy as np
from daylife import D, HABIT, dist, sigmoid


def _hidden(y, memory):
    return np.tanh(memory @ y.m[:, :4] + y.m[:, None, 4])


def predict(p, hand, area):
    """Yard's pre-update probability of an object event, even for fresh history."""
    y = p.y
    hidden = _hidden(y, y.memory[:, hand])[:, area]
    return 1 / (1 + np.exp(-((hidden * y.u[:, :8]).sum(1) + y.u[:, 8])))


def _law(p):
    y = p.y
    here = y.pos
    hand = (y.obj[:, 0] < 0).astype(int) + 2 * (y.obj[:, 1] < 0)
    memory = y.memory[y.r, hand]
    hidden = _hidden(y, memory)
    score = np.einsum('nki,ni->nk', hidden, y.v[:, :8]) + y.v[:, 8, None]
    val = 1 / (1 + np.exp(-np.where(memory[:, :, -1] == 0, 0., score)))
    weight = np.exp((val - .5) * 5 / .48)

    # Integrating over item ties leaves this action marginal unchanged.
    # Push is legal only at distance zero, when both tied items share here.
    near = np.where(hand > 0, -1, dist(here[:, None], y.obj).min(1))
    move = D[here]
    valid = move != here[:, None]
    legal = np.column_stack((valid, near <= 1, (near[:, None] == 0) & valid))
    dst = np.column_stack((move, here, move))
    region = np.select((dst == y.bin[:, :1], dst == y.bin[:, 1:],
                        dst >= 20, (dst == 2) | (dst == 7)), (0, 1, 2, 3), 4)
    mass = legal * weight[y.r[:, None], region]
    odds = mass.sum(1) / legal.sum(1)
    active = .05 + .9 * odds / (1 + odds)
    if p.mode in HABIT:
        # Invert the shift Days.play applies to the first uniform draw.
        active = sigmoid(np.log(active / (1 - active)) + 4.15 * p.routine[y.r, hand])
    prob = .94 * mass / mass.sum(1, keepdims=True) + .06 * legal / legal.sum(1, keepdims=True)
    return active, prob, hand


def policy(p):
    """Marginal action probabilities conditional on entering Days.play."""
    active, prob, hand = _law(p)
    result = np.column_stack((active[:, None] * prob, np.zeros_like(active), 1 - active))
    empty = hand == 0
    result[empty, 9] = result[empty, 4]
    result[empty, 4] = 0
    return result


def force(p, action):
    """Execute a legal action for every row, selecting item zero on a tie."""
    active, prob, hand = _law(p)
    draw = np.full((len(active), 3), .75)
    if action == 10:
        draw[:, 0] = (1 + active) / 2
    else:
        i = 4 if action == 9 else action
        if not (0 <= i < 9 and (prob[:, i] > 0).all() and
                (i != 4 or ((hand == 0) == (action == 9)).all())):
            raise ValueError(f"action {action} unavailable for at least one row")
        draw[:, 0] = active / 2
        draw[:, 1] = prob.cumsum(1)[:, i] - prob[:, i] / 2
    actual = p.play(np.ones(len(active), bool), draw)
    assert (actual == action).all()
    if action < 4:
        p.seen[:, action] += 1


def self_check(p):
    """Probe both sides of each nonempty CDF interval in the original play."""
    assert (p.seed, p.arm) == (12908, 'stable')
    q = deepcopy(p)
    for obj in (q, q.y):
        for k, arr in vars(obj).items():
            if isinstance(arr, np.ndarray):
                setattr(obj, k, arr[:4].copy())
    q.y.r = np.arange(4)
    q.y.pos.fill(12)
    q.y.obj[:] = [[12, 12], [-1, 8], [6, -1], [11, 13]]
    a = policy(q)
    np.testing.assert_allclose(a.sum(1), 1., rtol=0, atol=1e-14)
    active = 1 - a[:, 10]
    prob = a[:, :9].copy()
    prob[:, 4] += a[:, 9]
    prob /= active[:, None]
    eps = 1e-10
    checks = 0
    for tie in (.25, .75):
        for i in range(9):
            mask = prob[:, i] > 0
            end = prob[:, :i+1].sum(1)
            for u in (end - prob[:, i] + eps, end - eps):
                draw = np.column_stack((active - eps, u, np.full(4, tie)))
                trial = deepcopy(q)
                actual = trial.play(mask, draw)
                expected = np.where((i == 4) & (a[:, 9] > 0), 9, i)
                np.testing.assert_array_equal(actual, expected[mask])
                if i == 4:
                    assert (trial.y.obj[[0, 3], int(tie < .5)] == -1).all()
                checks += int(mask.sum())
        draw = np.column_stack((active + eps, np.full((4, 2), tie)))
        assert (deepcopy(q).play(np.ones(4, bool), draw) == 10).all()
        checks += 4
    return checks
