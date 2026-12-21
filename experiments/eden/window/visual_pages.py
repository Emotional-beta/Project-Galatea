"""003-A2 private visual pages. Only a local view and one's own action enter."""
import json
from pathlib import Path

import numpy as np
from numba import njit

LIMIT = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))['pages']
DAY = 144
VISIBLE, VANISHED, LEFT, SLEEP = range(4)
UNKNOWN = -128  # -1 is a valid relative displacement
PAGE = np.dtype([('tick', '<i4'), ('own_x', 'i1'), ('own_depth', 'i1'),
                 ('appearance', 'i1'), ('relative_dx', 'i1'), ('relative_depth', 'i1'),
                 ('act', 'i1'), ('outcome', 'i1'), ('delta_x', 'i1'), ('delta_depth', 'i1')])


@njit
def _write(begin, view, act, pages, head, size, pending, sleep, recall, after_sleep):
    for r in range(len(pages)):
        last = pending[r]
        for t in range(view.shape[1]):
            now = begin + t
            x, depth, shape, dx, distance = view[r, t]
            sleeping = act[r, t] == 13
            seen = not sleeping and depth >= 0 and shape >= 0
            if sleeping:
                sleep[r] = now

            # Complete the preceding slot before recall. Motion requires
            # two uninterrupted observations of the same appearance.
            if last['tick'] >= 0:
                if sleeping:
                    last['outcome'] = SLEEP
                elif depth < 0:
                    last['outcome'] = LEFT
                elif shape != last['appearance']:
                    last['outcome'] = VANISHED
                else:
                    last['outcome'] = VISIBLE
                    last['delta_x'] = dx - last['relative_dx']
                    last['delta_depth'] = distance - last['relative_depth']
                pages[r, head[r]] = last
                head[r] = (head[r] + 1) % LIMIT
                size[r] = min(size[r] + 1, LIMIT)
                last['tick'] = -1
            if not seen:
                continue

            for j in range(size[r]):
                page = pages[r, (head[r] - 1 - j) % LIMIT]
                if page['appearance'] == shape and page['tick'] // DAY < now // DAY:
                    recall[r, t] = page['tick']
                    if page['tick'] < sleep[r]:
                        after_sleep[r, t] = True
                        sleep[r] = -1
                    break

            last['tick'] = now
            last['own_x'], last['own_depth'] = x, depth
            last['appearance'] = shape
            last['relative_dx'], last['relative_depth'] = dx, distance
            last['act'] = act[r, t]
            last['outcome'] = -1
            last['delta_x'], last['delta_depth'] = UNKNOWN, UNKNOWN


def update(begin, view, act, previous=None):
    """Consume contiguous slots, returning a new NPZ-ready state and read log.

    head is the next write position. A pending tick of -1 denotes an empty
    slot. recall stores the latest prior-day matching tick or -1. after_sleep
    flags the first such retrieval of a pre-sleep page after each interruption.
    """
    n, steps = act.shape
    if view.shape != (n, steps, 5):
        raise ValueError('Expected five local fields per action')
    if previous is None:
        state = dict(pages=np.full((n, LIMIT), -1, PAGE), head=np.zeros(n, 'i4'),
                     size=np.zeros(n, 'i4'), pending=np.full(n, -1, PAGE),
                     sleep=np.full(n, -1, 'i4'))
    else:
        if previous['tick'].item() != begin or previous['pages'].shape != (n, LIMIT):
            raise ValueError('Expected the next contiguous slots for the same cohort')
        state = {key: previous[key].copy() for key in ('pages', 'head', 'size', 'pending', 'sleep')}
    record = dict(recall=np.full((n, steps), -1, 'i4'), after_sleep=np.zeros((n, steps), bool))
    _write(begin, view, act, **state, **record)
    pending = state['pending']
    pending[pending['tick'] < 0] = -1
    state['tick'] = np.array(begin + steps)
    return state, record
