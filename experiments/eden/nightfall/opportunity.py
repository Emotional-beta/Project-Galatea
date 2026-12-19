"""Descriptive overlap of independent solo records for the 002 handoff.

No shared world, interaction, new draws, or use of these distances in learning.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import ARMS, RAW, OUT, w, np, DAY
from life import tiny_load, BODY

G = w.grid(117)


def positions(s,arm):
    body = tiny_load(BODY/f'end366-{w.key(s,arm)}')
    with np.load(RAW/f'run-{w.key(s,arm)}') as f:
        z = f['trace']
        np.testing.assert_array_equal(body.ids,f['ids'])
        assert (body.tree[:,None,:]==z[:,:,10:12]).all()
        pos = np.column_stack([f['start'],z[:,:-1,0].astype(int)])
        free = z[:,:,5]<=10
    return body.first,G.X[pos].astype('i2'),G.Y[pos].astype('i2'),free


def tally(s,t,arm):
    a,x,y,f = positions(s,arm)
    b,u,v,h = positions(t,arm)
    same = a[:,None]==b[None,:]
    near = np.zeros_like(same,dtype='i4')
    close,steps = near.copy(), near.copy()
    assert x.shape[1]==u.shape[1]==84*DAY
    for lo in range(0,len(x),4):
        sl = slice(lo,lo+4)
        both = f[sl,None,:]&h
        dist = np.abs(x[sl,None,:]-u)+np.abs(y[sl,None,:]-v)
        near[sl] = (both&(dist<=3)).sum(2)
        close[sl] = (both&(dist<=1)).sum(2)
        steps[sl] = both.sum(2)
    for side,m in [('same',same),('opposite',~same)]:
        yield dict(a=s,b=t,arm=arm,side=side,pairs=m.sum(),free=steps[m].sum(),
                   within3=near[m].sum(),within1=close[m].sum(),never=(near[m]==0).sum())


if __name__=='__main__':
    records = []
    for s,t in [(12908,15311),(26219,27019)]:
        parts = [row for a in ARMS for row in tally(s,t,a)]
        records.extend(parts)
        for side in ('same','opposite'):
            total = {k:sum(r[k] for r in parts if r['side']==side)
                     for k in ('pairs','free','within3','within1','never')}
            records.append(dict(a=s,b=t,arm='all',side=side,**total))
            print(s,t,side,total,flush=True)
    w.write_csv(OUT/'overlap.csv',records)
