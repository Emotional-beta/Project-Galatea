"""Paired material studies. See PROTOCOL.md. Only local results are written."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from copy import deepcopy
import numpy as np
from core import World, Rules
from samples import strip, immersed, impulse, stiffness, displaced, escape, spanning

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)


def seeds(group,count):
    rng=np.random.default_rng([98213,group])
    return rng.choice(2**31-1000000,count,replace=False)+1000000


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def ledger(w):
    w.check()
    return dict(links=int(w.b.sum()),heat=int(w.h.sum()),binding=w.binding(),
                release=int(w.counters[3]),absorbed=int(w.counters[4]),
                removed=int(w.counters[2]),external=w.external,
                free=int((w.deg==0).sum()),pivots=int(w.counters[6]),
                moves=int(w.counters[5]),residual=w.residual())


def active_bands(w):
    # Inside each non-overlapping block of four columns, count only internal edges.
    edges=w.b.reshape(w.height,-1,4,2)
    return edges[:,:,:3,0].sum(axis=(0,2))+edges[:,:,:,1].sum(axis=(0,2))


def front():
    rows=[]
    paths=[]
    for seed in seeds(1,128):
        for arm,r in [('normal', Rules()),('collect',Rules(trap=True)),
                      ('fixed',Rules(mobility=0)),('fixed_collect',Rules(mobility=0,trap=True)),
                      ('isolated',Rules(mobility=0,loose=0,linked=0))]:
            for dose in ([0,3,4,8,12] if arm=='normal' else [12]):
                w=strip(int(seed),r)
                w.apply([6*w.width],dose)
                hits=np.full(7,-1)
                for t in range(8,385,8):
                    w.step(8)
                    assert w.residual()==0
                    band=active_bands(w)
                    hit=(hits<0)&(band>=16)
                    hits[hit]=t
                    if dose==12 and t in (8,32,64,96,128,160,192,224,256,288,320,352,384):
                        paths.append(dict(seed=seed,arm=arm,t=t,**{'zone'+str(i):v for i,v in enumerate(band)}))
                rows.append(dict(seed=seed,arm=arm,dose=dose,far=band[-1]/80,
                                 reached=int(hits[-1]>=0),arrival=hits[-1],
                                 **{'hit'+str(i):v for i,v in enumerate(hits)},**ledger(w)))
    write('front',rows)
    write('bands',paths)


def sheet():
    rows=[]
    for seed in seeds(2,96):
        for arm,r in [('normal',Rules()),('fixed',Rules(mobility=0))]:
            for dose in ([3,6,10,20] if arm=='normal' else [10]):
                hot=strip(int(seed),r,width=16,height=16,bonded=True)
                cells=np.arange(hot.size)
                hot.apply(cells,dose)
                hot.step(96)
                fast=deepcopy(hot)
                fast.apply(cells,0,clamp=True)
                fast.step(256)
                slow=deepcopy(hot)
                for _ in range(32):
                    slow.step(8)
                    slow.apply(cells,-1)
                slow.apply(cells,0,clamp=True)
                assert slow.rng==fast.rng and slow.tick==fast.tick==352
                for stage,w in [('hot',hot),('fast',fast),('slow',slow)]:
                    k=stiffness(w)
                    rows.append(dict(seed=seed,arm=arm,dose=dose,stage=stage,
                                     k=k,stiff=int(k>0),moved=displaced(w),
                                     span=int(spanning(w)),**ledger(w)))
    write('sheet',rows)


def old_partners(w):
    mask=w.b!=0
    i,j=w.ids[w.i[mask]],w.ids[w.j[mask]]
    body=(w.original>=1)&(w.original<=3)
    pair=body[i]&body[j]
    neighbour=(abs(i//w.width-j//w.width)+abs(i%w.width-j%w.width))==1
    return dict(old=int((neighbour&pair).sum()),internal=int(pair.sum()),
                foreign=int((body[i]^body[j]).sum()))


def clusters(w):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    mask=w.b!=0
    graph=coo_matrix((np.ones(mask.sum()),(w.i[mask],w.j[mask])),shape=(w.size,w.size))
    _,lbl=connected_components(graph,directed=False)
    core=(w.z>=1)&(w.z<=3)
    counts=np.bincount(lbl[core])
    return dict(large=int(counts.max()),free_core=int(((w.deg==0)&core).sum()))


def bath():
    rows=[]
    for seed in seeds(3,96):
        for arm,f,r in [('inert',0,Rules()),('cap',4,Rules()),('weak',4,Rules(cap_power=2)),
                        ('no_pivot',4,Rules(pivots=False))]:
            for dose in [2,6,10]:
                w=immersed(int(seed),r,fill=f)
                w.apply(np.arange(w.size),dose)
                for t in [128,512]:
                    w.step(t-w.tick)
                    rows.append(dict(seed=seed,arm=arm,dose=dose,tick=t,escaped=escape(w),
                                     **old_partners(w),**clusters(w),**ledger(w)))
    write('bath',rows)


def prior():
    rows=[]
    samples=json.loads((HERE.parent/'results/seeded.json').read_text(encoding='utf-8'))
    selected=[s for s in samples if s['width']==8]
    assert len(selected)==256
    for case,seed in zip(selected,seeds(4,256)):
        for arm in ('same','opposite'):
            z=np.array([[{'+':1,'-':2,'x':3}[v] for v in line] for line in case[arm]['grid']])
            for m,r in [('normal',Rules(freeze=True,mobility=0)),
                        ('flat',Rules(freeze=True,mobility=0,linked=.18))]:
                for axis,grid in [('x',z),('y',z.T)]:
                    w=World(grid,int(seed),bonded=True,rules=r)
                    impulse(w,64,1)
                    w.step(256)
                    frac=w.shape(w.h)[:,-4:].sum()/1024
                    rows.append(dict(seed=seed,source=case['seed'],arm=arm,model=m,
                                     axis=axis,prior=case[arm][axis],fraction=frac,**ledger(w)))
    write('prior',rows)


def main():
    functions={'front':front,'sheet':sheet,'bath':bath,'prior':prior}
    parser=argparse.ArgumentParser()
    parser.add_argument('choice',nargs='?',choices=[*functions,'all'],default='all')
    choice=parser.parse_args().choice
    for k,run in functions.items():
        if choice not in ('all',k):
            continue
        start=perf_counter()
        run()
        print(k,round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    main()
