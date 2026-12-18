from pathlib import Path
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
DAYS = ROOT.parents[1] / 'days'
sys.path.insert(0, str(DAYS))
from daylife import Days, DAY, ARMS

WEEK = DAY*7
CASES = [(arm,seed) for seed in (12908,15311,12301) for arm in ARMS]


def simulate(case):
    arm, seed = case
    key = f'{arm}-{seed}.npz'
    p = Days.load(DAYS/'results'/f'end-bothPause-b0500-{key}')
    assert (p.tick,p.arm,p.seed,p.burn,p.schedule)==(30*DAY,arm,seed,.5,'bothPause')
    assert p.ids.tolist()==[609] if seed==12301 else len(np.unique(p.ids))==len(p.ids)==256
    start = p.y.obj.copy()
    early = p.run(WEEK)
    q = p.select(np.arange(len(p.ids)))
    q.y.bin = q.y.bin[:,::-1].copy()
    late = p.run(WEEK)
    p.save(OUT/f'end-{key}')
    np.savez_compressed(OUT/f'log-{key}',ids=p.ids,trace=np.concatenate([early,late],1),start=start)
    swap = q.run(WEEK)
    np.savez_compressed(OUT/f'swap-{key}',ids=q.ids,trace=swap[:,:,:6].astype(np.int8))
    print(key, flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(simulate, CASES))
