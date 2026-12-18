"""Exploratory reruns. Change only the readout for imagined sensations."""
from neural import *
from itertools import product

PATTERNS = np.array(list(product([-1.,1.],repeat=4)))


def scale(y,r):
    # Every fully observed four-event pattern, including those never experienced.
    return np.sqrt(np.mean(estimate(y.m[r],y.v[r],PATTERNS)**2))


class Calibrated(Neural):
    def appraisal(self,r,hand,area):
        raw = super().appraisal(r,hand,area)
        if self.policy=='invert':
            return -raw
        rms = scale(self.y,r)
        return float(np.clip(raw*self.common/max(1e-12,rms),-.5,.5))


def execute(case):
    arm,seed,policy,common = case
    key = f'{arm}-{seed}.npz'
    p = Calibrated.load(OUT/f'entry-{key}')
    p.price,p.policy,p.common = 3,policy,common
    rms = [scale(p.y,r) for r in p.y.r]
    x,m = p.record(WEEK)
    started = m[:,:,0]==START
    own = np.load(OUT/f'net3-{key}')['notes']
    rows = []
    for r,idx in enumerate(p.ids):
        src = np.flatnonzero(own[r,:,0]==START)
        trial = np.flatnonzero(started[r])
        a = int(src[0]) if src.size else WEEK
        b = int(trial[0]) if trial.size else WEEK
        np.testing.assert_array_equal(m[r,:min(a,b),2],own[r,:min(a,b),2])
        rows.append(dict(arm=arm,seed=seed,policy=policy,id=idx,rms=rms[r],common=common,
                         before=int(a<WEEK),after=int(b<WEEK),starts=len(trial),
                         hits=int((m[r,:,0]==HIT).sum()),same=int(a==b and a<WEEK)))
    print(arm,seed,policy,int(started.any(1).sum()),flush=True)
    return rows


if __name__=='__main__':
    values = []
    for arm in ARMS[:2]:
        p = Neural.load(OUT/f'entry-{arm}-12908.npz')
        values.extend(scale(p.y,r) for r in p.y.r)
    common = float(np.median(values))
    high = float(np.median(values[:256]))
    variants = [('equal',common),('invert',common),('higher',high),('boost',2*high)]
    with ProcessPoolExecutor(6) as pool:
        rows = sum(pool.map(execute,[(a,s,k,level) for s in BATCHES for k,level in variants
                                     for a in ARMS[:2]]),[])
    write('sensitivity',rows)
    table = []
    for seed in BATCHES:
        take = np.random.default_rng([614,seed]).integers(256,size=(5000,256))
        for policy,level in variants:
            g,h = [[r for r in rows if (r['seed'],r['policy'],r['arm'])==(seed,policy,a)] for a in ARMS[:2]]
            assert all(r['id']==s['id'] for r,s in zip(g,h))
            delta = np.array([r['after']-s['after'] for r,s in zip(g,h)])
            lo,hi = np.percentile(delta[take].mean(1)*100,[2.5,97.5])
            table.append(dict(seed=seed,policy=policy,stable=sum(r['after'] for r in g),
                 replay=sum(r['after'] for r in h),pp=100*delta.mean(),lo=lo,hi=hi,
                 stable_rms=np.median([r['rms'] for r in g]),replay_rms=np.median([r['rms'] for r in h]),
                 common=level))
    write('sensitivity-summary',table)
