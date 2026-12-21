"""Check whether the selected 2-site witness has a persistent advantage."""
from study import seeds, OUT, write
from core import Rules
from same_axis import paths
from samples import stiffness, strip
from copy import deepcopy
from reheat import reheat
import numpy as np


def main():
    ref = stiffness(strip(1,width=16,height=16,bonded=True))
    start = next(w for stage,w in paths(323571753, Rules()) if stage=='fast')
    rested = deepcopy(start).step(512)
    assert (np.flatnonzero(rested.z != start.z)==[55,71]).all()
    for field in ('b', 'h', 'deg'):
        assert np.array_equal(getattr(rested,field),getattr(start,field))
    start.tick = rested.tick
    rows = []
    for rnd in seeds(10,256):
        a,b = deepcopy(rested),deepcopy(start)
        a.rng=b.rng=int(rnd)
        reheat(a)
        reheat(b)
        assert a.rng==b.rng
        x,y=stiffness(a)/ref,stiffness(b)/ref
        rows.append(dict(seed=rnd,kept=x,frozen=y,diff=x-y,absolute=abs(x-y),
                         kept_residual=a.residual(),frozen_residual=b.residual()))
    write('futures',rows)
    x=np.array([r['kept'] for r in rows])
    y=np.array([r['frozen'] for r in rows])
    rng=np.random.default_rng([73943,10])
    idx=rng.integers(len(rows),size=(5000,len(rows)))
    log=[f'n={len(x)} kept={x.mean():.6f} frozen={y.mean():.6f} '
         f'kept higher={sum(x-y>1e-8)} frozen higher={sum(y-x>1e-8)} ties={sum(abs(x-y)<=1e-8)}']
    for label,d in [('kept-frozen',x-y), ('absolute',abs(x-y))]:
        lo,hi = np.percentile(d[idx].mean(axis=1),[2.5,97.5])
        log.append(f'{label} {d.mean():.6f} [{lo:.6f},{hi:.6f}]')
    text='\n'.join(log)+'\n'
    (OUT/'futures.txt').write_text(text,encoding='utf-8')
    print(text)


if __name__=='__main__':
    main()
