"""No garden import. One private, fixed-size forward model per learner."""
import math
import numpy as np
from numba import njit
from journal import CFG, OLD, EVENT, NEW, NIGHT, END, SLEEP

H = CFG['width']
U = (6+2+7+1)*H
B = U + 8*H
P = B + 8
RATE = CFG['rate']
K = CFG['replays']
LIMIT = CFG['keep']
HALF_LIFE = CFG['half_life']
CUTOFF = round(-math.log2(CFG['threshold'])*HALF_LIFE)
SHRINK = CFG['shrink']
MODELS = tuple(CFG['models'])
ONLINE, TODAY, UNIFORM, FADE, SHRUNK, CAP, LAG = range(7)
assert MODELS == ('online','today','uniform','fade','shrink','cap','lag')
assert P == 296 and CUTOFF == 14
ANSWERS = ('same','last','counts','factor','blind') + MODELS + (
    'open','full','capopen','recent','last96')
N = len(ANSWERS)


def newborn(seed, identity):
    rng = np.random.default_rng([CFG['seed'],int(seed),int(identity),0])
    w = rng.normal(0, CFG['sd'], P).astype('f4')
    w[15*H:U] = 0
    w[B:] = 0
    return np.tile(w,(len(MODELS),1))


def quantiles(seed, identity, start, size):
    rng = np.random.default_rng([CFG['seed'],int(seed),int(identity),1])
    rng.bit_generator.advance(int(start)*K)
    return rng.random((size,K))


@njit(cache=True)
def forward(w, x, event):
    """Three active inputs: visible stage, moisture and kind of event."""
    h = np.empty(H, np.float64)
    z = np.empty(8, np.float64)
    for i in range(H):
        s = (w[(x%6)*H+i] + w[(6+x//6)*H+i] + w[(8+event)*H+i] + w[15*H+i])
        h[i] = math.tanh(s)
    for j in range(8):
        v = np.float64(w[B+j])
        for i in range(H):
            v += h[i]*w[U+i*8+j]
        z[j] = v
    return h, z


@njit(cache=True)
def guess(w, x, event):
    _, z = forward(w, x, event)
    return np.argmax(z[:6]) + 6*int(z[7] > z[6])


@njit(cache=True)
def learn(w, x, event, y):
    h, z = forward(w, x, event)
    for group in range(2):
        lo = 0 if group == 0 else 6
        hi = 6 if group == 0 else 8
        mx = z[lo:hi].max()
        total = 0.
        for j in range(lo,hi):
            z[j] = math.exp(z[j]-mx)
            total += z[j]
        for j in range(lo,hi):
            z[j] /= total
    z[y%6] -= 1.
    z[6+y//6] -= 1.
    for i in range(H):
        g = 0.
        for j in range(8):
            edge = U+i*8+j
            g += w[edge]*z[j]
            w[edge] -= RATE*z[j]*h[i]
        g *= RATE*(1.-h[i]*h[i])
        w[(x%6)*H+i] -= g
        w[(6+x//6)*H+i] -= g
        w[(8+event)*H+i] -= g
        w[15*H+i] -= g
    for j in range(8):
        w[B+j] -= RATE*z[j]


@njit(cache=True)
def rehearse(weights, book, size, night, draw):
    """Page indices in order: today, uniform, fading, 96-page fading.

    A capped learner can reproduce the last row using only a 96-page suffix.
    Calling before recording the next sleep number gives today's pages age 0.
    """
    selected = np.full((4,K), -1, np.int32)
    if not size:
        return selected
    fresh = size
    cdf = np.empty(size, np.float64)
    total = 0.
    for i in range(size-1,-1,-1):
        age = night-book[i,NIGHT]
        assert age >= 0
        if age == 0:
            fresh = i
        total += 2.**(-age/HALF_LIFE)
        cdf[size-1-i] = total
    if fresh == size:
        fresh = 0
    for k in range(K):
        q = draw[k]
        selected[0,k] = size-1-int(q*(size-fresh))
        selected[1,k] = size-1-int(q*size)
        for b in range(2):
            m = size if b == 0 else min(size,LIMIT)
            selected[b+2,k] = size-1-np.searchsorted(cdf[:m], q*cdf[m-1], side='right')
    weights[SHRUNK] *= SHRINK
    for model in range(1,7):
        row = 0 if model == TODAY else (1 if model == UNIFORM else (3 if model == CAP else 2))
        for j in selected[row]:
            assert 0 <= j < size
            if model == LAG and not j:
                continue
            x, e = book[j,OLD], book[j,EVENT]
            y = book[j-int(model == LAG),NEW]
            learn(weights[model], x, e, y)
    return selected


@njit(cache=True)
def tally(last, exact, phase, water, blind, book, i):
    x, e, y = book[i,OLD], book[i,EVENT], book[i,NEW]
    last[x,e] = i
    exact[x,e,y] += 1
    phase[x%6,e,y%6] += 1
    water[x//6,e,y//6] += 1
    blind[e,y] += 1


@njit(cache=True)
def mode(counts, prior):
    best = np.argmax(counts)
    return prior if counts[prior] == counts[best] else best


@njit(cache=True)
def answer(out, w, x, e, night, book, size, last, exact, phase, water, blind):
    """Neither the current outcome nor the location is an input."""
    j = last[x,e]
    found = j >= 0
    accessible = found and night-book[j,NIGHT] <= CUTOFF
    bounded = found and size-j <= LIMIT
    old_y = book[j,NEW] if found else x
    out[0] = x
    out[1] = old_y
    out[2] = mode(exact[x,e], x)
    out[3] = mode(phase[x%6,e], x%6) + 6*mode(water[x//6,e], x//6)
    out[4] = np.argmax(blind[e])
    for m in range(7):
        out[5+m] = guess(w[m], x, e)
    out[12] = old_y if accessible else out[5+FADE]
    out[13] = old_y if found else out[5+FADE]
    out[14] = old_y if bounded and accessible else out[5+CAP]
    out[15] = old_y if accessible else x
    out[16] = old_y if bounded else x


@njit(cache=True)
def course(weights, history, events, draws, start_night):
    """Consume a causal stream once. The only long-term input is personal history.

    The reference counts, lookup indices, predictions and benchmark grid are
    diagnostics. A checkpoint needs no reference tables or previous scores.
    """
    last = np.full((12,7),-1,np.int32)
    exact = np.zeros((12,7,12),np.int32)
    phase = np.zeros((6,7,6),np.int32)
    water = np.zeros((2,7,2),np.int32)
    blind = np.zeros((7,12),np.int32)
    size = len(history)
    book = np.empty((size+len(events),7),np.int32)
    book[:size] = history
    for j in range(size):
        tally(last, exact, phase, water, blind, book, j)
    pred = np.empty((len(events), N),np.uint8)
    refs = np.empty(len(events),np.int32)
    flags = np.empty(len(events),np.uint8)
    selected = np.empty((len(draws),4,K),np.int32)
    timing = np.empty((len(draws),2),np.int32)
    u = d = 0
    for row in events:
        e = row[EVENT]
        assert row[NIGHT] == start_night+d
        if e == SLEEP:
            timing[d,0] = row[END]
            timing[d,1] = size
            selected[d] = rehearse(weights, book, size, row[NIGHT], draws[d])
            d += 1
            continue
        x = row[OLD]
        answer(pred[u],weights,x,e,row[NIGHT],book,size,last,exact,phase,water,blind)
        refs[u] = last[x,e]
        flags[u] = row[7]
        # Only now reveal the outcome to either branch.
        book[size] = row[:7]
        tally(last, exact, phase, water, blind, book, size)
        for m in range(7):
            if m == LAG and not size:
                continue
            learn(weights[m],x,e,book[size-int(m == LAG),NEW])
        size += 1
        u += 1
    assert d == len(draws) and u+d == len(events)
    grid = np.empty((12,7,N),np.uint8)
    for x in range(12):
        for e in range(7):
            answer(grid[x,e],weights,x,e,start_night+d,book,size,last,exact,phase,water,blind)
    return (book[:size].copy(), pred[:u].copy(), refs[:u].copy(), flags[:u].copy(),
            timing, selected, grid, exact.sum(axis=2))
