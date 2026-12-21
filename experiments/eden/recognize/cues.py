"""003-E. Observer-local predictions from visible texture and place."""
import math

import numpy as np
from numba import njit

MODELS = ('last_any', 'last', 'scene', 'count', 'book', 'exact', 'net', 'blind', 'blend')
LIMIT = 96
RATE = .1
PAGE = np.dtype([('tick', '<i4'), ('mark', 'i1'), ('scene', 'i1'), ('y', 'i1')])


def empty(n):
    return dict(pages=np.full((n, LIMIT), -1, PAGE), head=np.zeros(n, 'u1'),
                last_any=np.full(n, -1, 'i1'), last=np.full((n, 16), -1, 'i1'),
                scenes=np.zeros((n, 4, 2), 'i4'), counts=np.zeros((n, 16, 2), 'i4'),
                weights=np.zeros((n, 21)), blind=np.zeros((n, 5)))


FIELDS = dict(last_any=('last_any',), last=('last',), scene=('scenes',), count=('counts',),
              book=('pages','head'), exact=('pages','head'), net=('weights',), blind=('blind',),
              blend=('pages','head','weights'))
_BYTES = {key: value.nbytes for key, value in empty(1).items()}
COST = {model: sum(_BYTES[key] for key in FIELDS[model]) for model in MODELS}
TOTAL_BYTES = sum(_BYTES.values())


@njit
def _run(tick, mark, scene, y, learn, pages, head, last_any, last, scenes, counts,
         weights, blind, prob, recall, exact_tick, learned):
    for i in range(len(mark)):
        for t in range(mark.shape[1]):
            m, s = mark[i,t], scene[i,t]
            if m < 0:
                continue
            hits, ones, local, local_ones = 0, 0, 0, 0
            for j in range(LIMIT):
                page = pages[i, (int(head[i])-1-j) % LIMIT]
                if page['tick'] < 0:
                    break
                if page['mark'] != m:
                    continue
                if not hits:
                    recall[i,t] = page['tick']
                hits += 1
                ones += page['y']
                if page['scene'] == s:
                    if not local:
                        exact_tick[i,t] = page['tick']
                    local += 1
                    local_ones += page['y']
            a = last_any[i] if last_any[i] >= 0 else .5
            b = last[i,m] if last[i,m] >= 0 else .5
            place = (1+scenes[i,s,1])/(2+scenes[i,s,0]+scenes[i,s,1])
            texture = (1+counts[i,m,1])/(2+counts[i,m,0]+counts[i,m,1])
            book = (1+ones)/(2+hits)
            exact = (1+local_ones)/(2+local)
            w, v = weights[i], blind[i]
            net = 1/(1+math.exp(-(w[0]+w[1+m]+w[17+s])))
            masked = 1/(1+math.exp(-(v[0]+v[1+s])))
            prob[i,t,:] = (a, b, place, texture, book, exact, net, masked, .5*(book+net))
            label = y[i,t]
            if label < 0 or not learn[i,t]:
                continue
            last_any[i] = last[i,m] = label
            scenes[i,s,label] += 1
            counts[i,m,label] += 1
            slot = pages[i,head[i]]
            slot['tick'], slot['mark'], slot['scene'], slot['y'] = tick[i,t], m, s, label
            head[i] = (head[i]+1) % LIMIT
            delta = RATE*(label-net)
            w[0] += delta
            w[1+m] += delta
            w[17+s] += delta
            delta = RATE*(label-masked)
            v[0] += delta
            v[1+s] += delta
            learned[i] += 1


def run(tick, mark, scene, y, initial=None, learn=None):
    """Predict before each update. An unknown outcome or false mask skips every write."""
    arrays = tuple(np.asarray(a) for a in (tick, mark, scene, y))
    tick, mark, scene, y = arrays
    if mark.ndim != 2 or any(a.shape != mark.shape or a.dtype.kind not in 'iu' for a in arrays):
        raise ValueError('Expected aligned two-dimensional integer arrays')
    if learn is None:
        learn = True
    learn = np.asarray(learn)
    if learn.dtype.kind != 'b' or learn.shape not in ((), mark.shape):
        raise ValueError('Expected a boolean or a boolean mask matching mark')
    valid = mark >= 0
    if (np.any((mark < -1) | (mark > 15)) or np.any(valid & ((scene < 0) | (scene > 3)))
            or np.any(valid & ((y < -1) | (y > 1)))
            or np.any(valid & ((tick < 0) | (tick > np.iinfo('i4').max)))):
        raise ValueError('Invalid time, visible texture, scene or outcome')
    n = len(mark)
    state = empty(n)
    if initial is not None:
        for key, field in state.items():
            src = initial[key]
            if src.shape != field.shape or src.dtype != field.dtype:
                raise ValueError('Invalid observer state: '+key)
            field[:] = src
    clock = np.where(valid, tick, -1).astype('i4')
    if mark.shape[1]:
        prior = np.maximum.accumulate(clock, axis=1)
        latest = state['pages']['tick'].max(1)
        if np.any(valid & ((prior > clock) | (clock < latest[:,None]))):
            raise ValueError('An observation predates its context')
    log = dict(prob=np.full((*mark.shape, len(MODELS)), -1, 'f4'),
               recall=np.full(mark.shape, -1, 'i4'), exact_tick=np.full(mark.shape, -1, 'i4'),
               learned=np.zeros(n, 'i4'))
    _run(clock, mark.astype('i1'), scene.astype('i1'), y.astype('i1'),
         np.ascontiguousarray(np.broadcast_to(learn, mark.shape)), **state, **log)
    log['models'] = np.array(MODELS)
    return log, state


def predict(state, mark, scene):
    """Evaluate a grid of questions at the current memory boundary, without writing."""
    mark = np.asarray(mark)
    tick = np.broadcast_to(state['pages']['tick'].max(1).clip(min=0)[:,None], mark.shape)
    return run(tick, mark, scene, np.full(mark.shape, -1, 'i1'), state, False)[0]['prob']
