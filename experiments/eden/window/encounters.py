"""003-A encounter counts on aligned, pre-action observations."""

import numpy as np


def _segments(mutual, free_indices):
    """Return all starts and the start, end and first free tick of valid runs.

    Flat indices preserve chronological order within each pair. Find boundaries
    on the time axis first so neighbouring rows never share a run.
    """
    starts = mutual.copy()
    starts[:, 1:] &= ~mutual[:, :-1]
    ends = mutual.copy()
    ends[:, :-1] &= ~mutual[:, 1:]
    starts, ends = np.flatnonzero(starts), np.flatnonzero(ends)
    # Every free tick belongs to a run. Keep its first occurrence per run.
    run = np.searchsorted(ends, free_indices)
    first = np.diff(run, prepend=-1) != 0
    valid = run[first]
    return starts, starts[valid], ends[valid], free_indices[first]


def _first(mask):
    if not mask.shape[1]:
        return np.full(mask.shape[0], -1, dtype=int)
    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1)


def measure(begin, geometric, seen_a, seen_b, free_a, free_b,
            can_leave_a, can_leave_b, sleep_a, sleep_b) -> dict[str, np.ndarray]:
    """Summarize boolean (pairs, steps) traces, one value per pair.

    begin is the absolute zero-based tick. A run belongs to the day of its
    first mutually visible free tick. first_triple is relative to begin.
    """
    pairs, steps = geometric.shape
    stride = max(steps, 1)
    mutual = seen_a & seen_b
    free = mutual & free_a & free_b
    triples = free[:, :-2] & free[:, 1:-1] & free[:, 2:]
    indices = np.flatnonzero(free)
    starts, valid, ends, first = _segments(mutual, indices)

    def counts(rows):
        return np.bincount(rows, minlength=pairs)

    def day_counts(ticks):
        rows = ticks // stride
        days = (begin + ticks % stride) // 144 + 1
        new_day = (np.diff(rows, prepend=-1) != 0) | (np.diff(days, prepend=-1) != 0)
        return counts(rows[new_day])

    days = day_counts(first)
    first_free = _first(free)
    # The widest interval between valid runs covers all possible sleep gaps.
    left = np.full(pairs, steps, dtype=int)
    right = np.full(pairs, -1, dtype=int)
    np.minimum.at(left, ends // stride, ends % stride)
    np.maximum.at(right, valid // stride, valid % stride)
    time = np.arange(steps)
    between = (left[:, None] < time) & (time < right[:, None])

    # Bridge a single missing observation without adding free ticks.
    bridged = mutual.copy()
    bridged[:, 1:-1] |= mutual[:, :-2] & mutual[:, 2:]
    gap_first = _segments(bridged, indices)[3]
    return {
        "geometric_ticks": geometric.sum(axis=1),
        "seen_a_ticks": seen_a.sum(axis=1),
        "seen_b_ticks": seen_b.sum(axis=1),
        "seen_a_free_ticks": (seen_a & free_a).sum(axis=1),
        "seen_b_free_ticks": (seen_b & free_b).sum(axis=1),
        "mutual_ticks": mutual.sum(axis=1),
        "mutual_segments": counts(starts // stride),
        "free_ticks": free.sum(axis=1),
        "valid_segments": counts(first // stride),
        "valid_days": days,
        "repeat_days": days >= 2,
        "repeat_days_gap": day_counts(gap_first) >= 2,
        "first_day": np.where(first_free < 0, -1, (begin + first_free) // 144 + 1),
        "triples": triples.sum(axis=1),
        "first_triple": _first(triples),
        "repeat_sleep": (between & sleep_a).any(axis=1) & (between & sleep_b).any(axis=1),
        "can_leave_ticks": (free & can_leave_a & can_leave_b).sum(axis=1),
    }
