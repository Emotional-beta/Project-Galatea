"""Exhaustive binary search on the 4x4 patch: indistinguishable contact counts."""
from itertools import combinations

import numpy as np


def signature(z):
    def counts(a, b):
        return tuple(int(((a == x) & (b == y)).sum())
                     for x in (1,-1) for y in (1,-1))
    return (tuple(z[0]), tuple(z[-1]), counts(z[:, :-1], z[:, 1:]),
            counts(z[:-1], z[1:]))


def crosses(z):
    n = len(z)
    todo = [(0, x) for x in range(n)]
    seen = set(todo)
    for y, x in todo:
        for j, i in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):
            if (0 <= j < n and 0 <= i < n and (j,i) not in seen
                    and z[y,x] != z[j,i]):
                if j == n-1:
                    return True
                seen.add((j,i))
                todo.append((j,i))
    return False


def find_pair():
    groups = {}
    for positive in combinations(range(16), 8):
        z = -np.ones((4,4), np.int8)
        z.flat[list(positive)] = 1
        key = signature(z)
        groups.setdefault(key, ([], []))[int(crosses(z))].append(z)
    terms = [g for g in groups.values() if g[0] and g[1]]
    options = ((a,b) for off,on in terms for a in off for b in on)
    def rank(ab):
        a,b = ab
        y,x = np.where(a!=b)
        return (len(y), int((a[:, [0,-1]] != b[:, [0,-1]]).sum()),
                int(np.ptp(y)+np.ptp(x)))
    a,b = min(options, key=rank)
    return a,b,dict(groups=len(groups), ambiguous=len(terms),
                    samples=sum(len(x)+len(y) for x,y in terms),
                    errors=sum(min(len(x),len(y)) for x,y in terms))


if __name__ == "__main__":
    print(find_pair())
