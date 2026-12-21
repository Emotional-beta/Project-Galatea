"""Matched phase experiment. See SEEDS.md for placement and evaluation."""
from experiment import OUT, write_csv
from sheet import prepare, stock, lattice, process, schedules, conductance, render
from summary import interval

from pathlib import Path
import numpy as np
import csv
import json


def templates(n, width, seed):
    rng=np.random.default_rng([453,seed])
    mask=np.zeros((n,n),bool)
    left=(n-width)//2
    block=slice(left,left+width)
    for r in (2,n-4):
        mask[r:r+2,block]=True
    zz=np.where(np.indices((n,n)).sum(0)%2,1,-1).astype(np.int8)
    if rng.integers(2):
        zz*=-1
    for r in (2,n-4):
        piece=zz[r:r+2,block]
        negative=np.flatnonzero(piece==-1)
        piece.flat[rng.choice(negative,width//2,replace=False)]=-2
    k=int((~mask).sum())//4
    zz[~mask]=rng.permutation(np.repeat([1,-1,-2],[2*k,k,k]))
    other=zz.copy()
    # Swap adjacent columns in each row of the lower seed.
    a=other[n-4:n-2,block]
    a[:]=a[:,np.arange(width)^1]
    return mask,zz,other


def make(n,width,seed):
    mask,same,opposite=templates(n,width,seed)
    _,trials,draws=prepare(n,seed,sweeps=120)
    a,b,_=lattice(n)
    blocked=mask.ravel()[a]|mask.ravel()[b]
    trials[:96][blocked[trials[:96]]]=-1
    temps=np.r_[schedules()['slow'],np.zeros(24)]
    order=np.random.default_rng([82,seed]).permutation(n*n)
    for label,z in [('same',same),('opposite',opposite)]:
        y=process(z,trials,draws,temps)
        assert np.array_equal(np.sort(y.ravel()),np.sort(stock(n).ravel()))
        yield label,z,y
        if n==16 and width==8:
            yield label+'_shuffled',z,y.ravel()[order].reshape(n,n)


def metric(z):
    x,y=conductance(z.T),conductance(z)
    return dict(x=x,y=y,directional=int(x>0 and y==0),reverse=int(y>0 and x==0),
                dx=x-y,weak_dx=conductance(z.T,.01)-conductance(z,.01))


def analyze(rows):
    lines=[]
    for n,w,shuf in [(16,8,''),(16,2,''),(32,16,''),(32,2,''),(16,8,'_shuffled')]:
        group=[r for r in rows if r['n']==n and r['width']==w]
        a,b=([r for r in group if r['arm']==label+shuf] for label in ('same','opposite'))
        assert [r['seed'] for r in a]==[r['seed'] for r in b]
        lines.append(f'n={n}, width={w}, samples={len(a)} {shuf}')
        for name in ('directional','reverse','x','y','dx','weak_dx'):
            left=np.array([r[name] for r in a])
            right=np.array([r[name] for r in b])
            diff=right-left
            lo,hi=interval(diff,n)
            lines.append(f'{name}  same {left.mean():.6f}  opposite {right.mean():.6f}  diff {diff.mean():.6f}  [{lo:.6f}, {hi:.6f}]')
    return '\n'.join(lines)+'\n'


def main():
    rows=[]
    views=[]
    for n,start,count in [(16,41000,256),(32,51000,128)]:
        for width in (n//2,2):
            for seed in range(start,start+count):
                view=dict(seed=seed,width=width)
                for label,z,y in make(n,width,seed):
                    stats=metric(y)
                    rows.append(dict(n=n,width=width,seed=seed,arm=label,**stats))
                    if n==16 and '_' not in label:
                        view[label]=dict(before=render(z),grid=render(y),**stats)
                if n==16:
                    views.append(view)
            print(n,width,flush=True)
    write_csv('seeded.csv',rows)
    result=analyze(rows)
    (OUT/'seeded.txt').write_text(result,encoding='utf-8')
    (OUT/'seeded.json').write_text(json.dumps(views,separators=(',',':')),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':
    main()
