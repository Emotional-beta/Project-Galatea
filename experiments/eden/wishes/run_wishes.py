"""Run after natural/simulate.py. CPU only. No shared parameter updates."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from wish import Wish, OUT, NAT, ARMS, WEEK, BEGIN, POLICIES, np


def run(case):
    arm,seed,policy = case
    key = f'{arm}-{seed}.npz'
    started = perf_counter()
    snap = OUT/f'entry-{key}'
    if policy=='warm':
        p = Wish.attach(arm,seed)
        x = p.run(WEEK)
        with np.load(NAT/f'log-{key}') as z:
            np.testing.assert_array_equal(z['ids'],p.ids)
            np.testing.assert_array_equal(x,z['trace'][:,:WEEK])
        assert p.tick==BEGIN
        p.save(snap)
    else:
        p = Wish.load(snap)
        p.policy = policy
        x,m = p.record(WEEK)
        assert np.all((x[:,:,5]<=10)|(m[:,:,0]==0))
        if policy=='own':
            p.save(OUT/f'end-{key}')
        np.savez_compressed(OUT/f'{policy}-{key}',ids=p.ids,trace=x,notes=m)
    print(key,policy,round(perf_counter()-started,2),int(p.times.sum()),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases = [(a,s) for s in (12908,15311,12301) for a in ARMS]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,[(a,s,'warm') for a,s in cases]))
        list(pool.map(run,[(a,s,k) for k in POLICIES for a,s in cases]))
