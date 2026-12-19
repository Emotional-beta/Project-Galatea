"""Local observations -> dated notes. No hidden weather or absent bed enters a note."""
from pathlib import Path
import json
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
START = CFG['from'] * 144
HALF = 72
# origin and end are zero-based absolute ten-minute ticks; age is an onset index.
ORIGIN, END, SITE, OLD, EVENT, NEW, NIGHT, FLAG = range(8)
SLEEP = 7
PAGE = np.dtype([('origin','<u4'),('end','<u4'),('site','u1'),('old','u1'),
                 ('event','u1'),('new','u1'),('night','<u4')])
assert PAGE.itemsize == 16


def pack(pages):
    out = np.empty(len(pages), dtype=PAGE)
    for k, name in enumerate(PAGE.names):
        out[name] = pages[:,k]
    return out


def unpack(book):
    return np.column_stack([book[k] for k in PAGE.names]).astype('i4')


def empty_eyes():
    # Per site: last sight and state, pinned sight and state, intervening hand.
    return np.full((4,5), -1, 'i4')


@njit(cache=True)
def code(x):
    return x%10 + 6*(x//10)


@njit(cache=True)
def observe(begin, sight, hands, sleeping, rain, eyes, asleep, nights):
    """Emit events in order. The only retained visual state is 'eyes'.

    Flags for half-day cases: 1 sleep pin, 2 pin superseded by hand,
    3 ordinary consecutive blocks. Hand and onset use 0. Flags stay in lab.
    """
    out = np.empty((2*len(hands), 8), np.int32)
    i = 0
    for h in range(len(hands)):
        t = begin+h
        if sleeping[h]:
            assert sight[h,0] == -1 and hands[h] < 0
            if not asleep:
                for j in range(4):
                    eyes[j,2] = eyes[j,0]
                    eyes[j,3] = eyes[j,1]
                    eyes[j,4] = 0
                out[i] = (t, t, 4, 0, SLEEP, 0, nights, 0)
                i += 1
                nights += 1
            asleep = True
            continue
        asleep = False
        j = np.int64(sight[h,0])
        k = int(hands[h])
        if j < 0:
            assert k < 0
            continue
        before, after = code(sight[h,1]), code(sight[h,2])
        assert 0 <= before < 12 and 0 <= after < 12
        last, old, pt, px, intervened = eyes[j]
        if last >= 0 and last//HALF == t//HALF-1:
            flag = 3
            if pt >= 0 and pt//HALF == last//HALF:
                if intervened:
                    flag = 2
                else:
                    flag, last, old = 1, pt, px
            out[i] = (np.int64(last), t, j, np.int64(old), 5+int(rain[h]), before, nights, flag)
            i += 1
        if k >= 0:
            assert 0 <= k < 4
            event = 0 if k == 0 else (1+int(sight[h,3] == 0) if k == 1 else k+1)
            out[i] = (t, t, j, before, event, after, nights, 0)
            i += 1
            eyes[j,4] = 1
        else:
            assert before == after
        eyes[j,0] = t
        eyes[j,1] = after
    return out[:i].copy(), asleep, nights
