"""118 bytes of personal state. No access to engine objects or outcome labels."""
from itertools import combinations

import numpy as np

H = 6
EMPTY = 255
FIELDS = ('book', 'film', 'wire', 'flash')
POWERS = np.array([1, 3, 9, 27], dtype='u1')
DECODE = ((np.arange(81)[:, None] // POWERS) % 3 - 1).astype('i1')
# Same schema as G. These tables are common to everyone and contain no
# fitted parameters. They only convert bits into three-valued observations.
pairs = [(i, -1) for i in range(7)] + list(combinations(range(7), 2))
SPECS = [(0, -1, -1)] + [(a, i, j) for a in range(H) for i, j in pairs]
AGE, LEFT, RIGHT = np.array(SPECS).T
BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype('u1')
BITS[:128, 4:7] = 2     # Never glimpsed. Self-actions remain known.
BITS[:, 7] = 0           # Padding for a one-feature hypothesis.
STATES = (3*BITS[:, LEFT] + BITS[:, RIGHT]).T
SWITCH = np.array([3*(LEFT == k) + (RIGHT == k) for k in range(4)]).T
BIT = np.array([1, 2, 4, 8], dtype='u1')
# A valid book cell is either unseen (no self-contact, all sights
# unknown), or fully observed. Each rule has at most five live states.
PUBLIC = np.r_[0,128:256]
SHORT = np.full((len(SPECS),9),255,'u1')
LIVE = np.full((len(SPECS),5),-1,int)
for rule, row in enumerate(STATES[:,PUBLIC]):
    possible = np.unique(row)
    assert len(possible)<=5
    LIVE[rule,:len(possible)] = possible
    SHORT[rule,possible] = np.arange(len(possible))


def reduce_counts(wire):
    if wire.shape[2]!=19:
        raise ValueError('Expected the full nine-context table')
    n=len(wire)
    pairs=wire[:,:,1:].reshape(n,2,9,2)
    short=np.zeros((n,2,11),'u1')
    short[:,:,0]=wire[:,:,0]
    index=LIVE[wire[:,:,0]]
    picked=pairs[np.arange(n)[:,None,None],np.arange(2)[:,None],index]
    picked[index<0]=0
    short[:,:,1:]=picked.reshape(n,2,10)
    return short


def encode(hand):
    return ((hand + 1).astype('u1') * POWERS).sum(axis=-1, dtype='u1')


def compress(score, counts, recent, when, capacity):
    """Convert only information available in the G mind. Start at day end."""
    n = len(score)
    rule = score.argmax(2)
    data = counts[np.arange(n)[:, None], np.arange(2), rule].astype('i4')
    while (data > 255).any():
        big = (data > 255).any(-1)
        data[big] = (data[big]+1)//2
    wire = np.concatenate([rule[:, :, None], data.reshape(n, 2, 18)], 2).astype('u1')
    old = (recent == 1) @ (1 << np.arange(7))
    seen = recent[:, :, :, 4] != 2
    book = np.zeros((n, 4, H+1), 'u1')
    # Column zero is always today. The first rollover happens at 08:00.
    book[:, :, :H] = old + 128*seen
    film = np.full((n, capacity, 3), EMPTY, 'u1')
    for row in range(n):
        episodes = [(a, -int(when[row, s, a, k]), s, k)
                    for s, a, k in zip(*np.nonzero(when[row] >= 0))]
        for m, (a, negslot, s, k) in enumerate(sorted(episodes)[:capacity]):
            film[row, m, :2] = a*16 + s*4 + k, -negslot
    return book, film, wire, np.zeros((n, 4), 'u1')


def rollover(book, film):
    book[:, :, 1:] = book[:, :, :-1].copy()
    book[:, :, 0] = 0
    addr = film[:, :, 0]
    valid = addr < H*16
    addr[valid] += 16
    film[~valid] = EMPTY


def store(book, film, rows, sites, kinds, slot, hand):
    bits = BIT[kinds]
    first = (book[rows, sites, 0] & bits) == 0
    book[rows, sites, 0] |= bits
    r = rows[first]
    if len(r) and film.shape[1]:
        film[r, 1:] = film[r, :-1]
        film[r, 0, 0] = 4*sites[first] + kinds[first]
        film[r, 0, 1] = slot
        film[r, 0, 2] = encode(hand[first])
    return first


def associates(wire, past, view, update=False):
    """One already visited site per row. Score both observed sensory channels.
    past is a local tape [today, yesterday, ...]. view has only two bits.
    Return channel strengths indexed by age and gesture, then learn in place.
    """
    m = len(past)
    r = np.arange(m)[:, None]
    c = np.arange(2)
    rule = wire[:, :, 0]
    age = AGE[rule]
    flags = past[r, age + 1]
    context = STATES[rule, flags]
    offset = SWITCH[rule] * BITS[flags, :4]
    without = context[:, :, None] - offset
    if wire.shape[2] == 11:
        context = SHORT[rule,context]
        without = SHORT[rule[:,:,None],without]
    trials = wire[:, :, 1:].reshape(m, 2, (wire.shape[2]-1)//2, 2)
    here = trials[r, c, context]
    fit = (1.+here[:, :, 1]) / (2.+here.sum(-1))
    empty = trials[r[:, :, None], c[:, None], without]
    blank = (1.+empty[:, :, :, 1]) / (2.+empty.sum(-1))
    dif = (fit[:, :, None] - blank) * (2.*view[:, :, None] - 1.)
    support = np.zeros((m, 2, H, 4))
    support[r, c, age] = dif
    if update:
        # Saturation is per context, not per individual or per channel.
        full = here[r, c, view] == 255
        here[full] = (here[full].astype('u2')+1)//2
        here[r, c, view] += 1
        trials[r, c, context] = here
    return support


def compete(film, site, strength, threshold):
    """Use no slot, hand content or external timestamp to select a trace."""
    m = len(site)
    if not film.shape[1]:
        return np.full(m, -1), np.zeros(m)
    addr = film[:, :, 0]
    day = addr >> 4
    same_place = ((addr >> 2) & 3) == site[:, None]
    ok = same_place & (day > 0) & (day <= H)
    r = np.arange(m)
    s = strength[r[:, None], np.clip(day, 1, H)-1, addr & 3]
    s[~ok] = 0.
    winner = s.argmax(1)
    top = s[r, winner]
    return np.where(top >= threshold, winner, -1), top
