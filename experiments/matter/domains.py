"""Follow-up: identify the blocking boundaries, then try all one-swap repairs."""
from collections import deque
from itertools import product
import json

from experiment import OUT, write_csv
from sheet import contacts, conductance, lattice
from witness import crosses

import numpy as np


def barriers(z):
    """Minimum number of unbonded contacts on any top-bottom path, using 0-1 BFS."""
    n=len(z)
    queue=deque((0,x) for x in range(n))
    d=np.full((n,n),n+1)
    d[0]=0
    while queue:
        y,x=queue.popleft()
        for j,i in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
            if not (0<=j<n and 0<=i<n):
                continue
            cost=int(z[y,x]==z[j,i])
            if d[j,i]>d[y,x]+cost:
                d[j,i]=d[y,x]+cost
                if cost:
                    queue.append((j,i))
                else:
                    queue.appendleft((j,i))
    return int(min(d[-1]))


def repairs(z):
    a,b,_=lattice(len(z))
    old=contacts(z)
    hits=[]
    free=0
    for i,j in zip(a,b):
        if z.flat[i]==z.flat[j]:
            continue
        q=z.copy()
        q.flat[i],q.flat[j]=q.flat[j],q.flat[i]
        change=contacts(q)-old
        free+=int(change>=0)
        if crosses(q):
            hits.append((change,int(i),int(j)))
    return dict(nonlosing=free,repairs=len(hits),free_repairs=sum(t[0]>=0 for t in hits),
                best_delta=max(hits)[0] if hits else '')


def signs(s):
    return np.array([[1 if c=='+' else -1 for c in line] for line in s],dtype=np.int8)


def main():
    data=json.loads((OUT/'samples.json').read_text(encoding='utf-8'))
    failures=[]
    for ex in data['cases']:
        f,s=ex['fast'],ex['slow']
        z=signs(s['grid'])
        assert (barriers(z)==0)==bool(s['through'])
        if f['through'] and not s['through']:
            between=(z[1:]!=z[:-1]).sum(1)
            failures.append(dict(seed=ex['seed'], fast_b=f['b'],slow_b=s['b'],
                                 fast_g=f['g'],slow_side=s['side'],g_weak_fast=f['leak'],
                                 g_weak_slow=s['leak'],barriers=barriers(z),
                                 min_row=int(min(between)),**repairs(z)))
    write_csv('exceptions.csv',failures)
    for r in failures:
        print(r['seed'],r['fast_b'],r['slow_b'],round(r['fast_g'],4),round(r['slow_side'],4),
              r['barriers'],r['min_row'],r['nonlosing'],r['repairs'],r['free_repairs'],r['best_delta'])
    for test in (lambda r:r['slow_b']>r['fast_b'],lambda r:r['slow_side']>0,
                 lambda r:r['g_weak_slow']>r['g_weak_fast'],lambda r:r['min_row']==0,
                 lambda r:r['repairs']>0,lambda r:r['free_repairs']>0):
        print(sum(map(test,failures)))


if __name__=='__main__':
    main()
