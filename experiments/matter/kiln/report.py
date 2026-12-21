"""Summaries from raw paired observations. Uses no simulation code."""
from pathlib import Path
import csv
import sys
import numpy as np

OUT=Path(__file__).resolve().parent/'results'


def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        if 'residual' in r:
            assert int(r['residual'])==0
    return rows


def subset(rows,**props):
    return sorted([r for r in rows if all(r[k]==str(v) for k,v in props.items())],
                  key=lambda r:int(r['seed']))


def col(rows,key):
    return np.array([float(r[key]) for r in rows])


def desc(rows,keys):
    return ' '.join(f'{k}={col(rows,k).mean():.6f}' for k in keys.split())


def diff(a,b,key,code):
    assert np.array_equal(col(a,'seed'),col(b,'seed'))
    assert len(np.unique(col(a,'seed')))==len(a)
    x=col(a,key)-col(b,key)
    rng=np.random.default_rng([73943,code])
    lo,hi=np.percentile(x[rng.integers(len(x),size=(5000,len(x)))].mean(axis=1),[2.5,97.5])
    return f'{key} {x.mean():.6f} [{lo:.6f},{hi:.6f}] higher {sum(x>1e-10)} lower {sum(x< -1e-10)}'


def front():
    rows=load('front')
    assert len(rows)==128*9
    for dose in [0,3,4,8,12]:
        for arm in (['normal'] if dose!=12 else ['normal','collect','fixed','fixed_collect','isolated']):
            r=subset(rows,dose=dose,arm=arm)
            times=col(r,'arrival')
            on=times[times>=0]
            print('spark',dose,arm,'arrivals',len(on),'median',np.median(on) if len(on) else '-',
                  desc(r,'far links heat removed'))
            if dose==12:
                hits=np.stack([col(r,'hit'+str(i)) for i in range(7)],axis=1)
                complete=hits[hits[:,-1]>=0]
                if len(complete):
                    print('  all bands reached in order',np.sum((np.diff(complete)>=0).all(axis=1)&(complete[:,0]>=0)),
                          'band medians incl -1',np.median(complete,axis=0))
    for a,b in [('normal','collect'),('fixed','fixed_collect')]:
        x=subset(rows,dose=12,arm=a)
        y=subset(rows,dose=12,arm=b)
        for k in ['far','reached']:
            print(a,b,diff(x,y,k,1))
    print('first',next(r for r in rows if r['arm']=='normal' and r['dose']=='12'))


def sheet():
    rows=load('sheet')
    assert len(rows)==96*5*3
    for arm in ['normal','fixed']:
        for dose in ([3,6,10,20] if arm=='normal' else [10]):
            for stage in ['hot','fast','slow']:
                r=subset(rows,dose=dose,stage=stage,arm=arm)
                print('sheet',arm,dose,stage,desc(r,'links k stiff span moved external'))
                if stage!='hot': assert not col(r,'heat').any()
            a,b=[subset(rows,dose=dose,stage=t,arm=arm) for t in ['slow','fast']]
            print('  slow-fast',diff(a,b,'k',2))


def bath():
    rows=load('bath')
    assert len(rows)==96*4*3*2
    for t in [128,512]:
        for dose in [2,6,10]:
            for arm in ['inert','cap','weak','no_pivot']:
                r=subset(rows,dose=dose,tick=t,arm=arm)
                print('bath',t,dose,arm,desc(r,'escaped old internal foreign large free_core heat'))
            x,y=[subset(rows,dose=dose,tick=t,arm=a) for a in ('cap','inert')]
            print('  cap-inert',diff(x,y,'escaped',3))


def prior():
    rows=load('prior')
    assert len(rows)==256*8
    for m in ['normal','flat']:
        pairs=[]
        for arm in ['same','opposite']:
            x,y=[subset(rows,arm=arm,model=m,axis=r) for r in ['x','y']]
            assert np.array_equal(col(x,'source'),col(y,'source'))
            pair=[dict(seed=r['seed'],dx=float(r['fraction'])-float(s['fraction'])) for r,s in zip(x,y)]
            print('prior',m,arm,'x',desc(x,'fraction'),'y',desc(y,'fraction'),desc(pair,'dx'))
            if m=='flat':
                assert not col(pair,'dx').any()
            pairs.append(pair)
        print('  opposite-same',diff(pairs[1],pairs[0],'dx',4))


if __name__=='__main__':
    for func in [front,sheet,bath,prior]:
        if len(sys.argv)==1 or func.__name__ in sys.argv[1:]:
            func()
