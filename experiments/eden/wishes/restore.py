"""Move an item after a completed intention. Branch only after success."""
from neural import *
from collections import defaultdict


class Relocation:
    def step(self):
        r = np.flatnonzero(self.reset_at==self.tick)
        if r.size:
            j = self.which[r]
            assert np.all(self.y.obj[r,j]==self.dest[r]) and np.all(self.target[r]<0)
            self.origin[r,j] = self.y.obj[r,j] = self.source_cell[r]
        return super().step()

    def propose(self,r,u,note):
        if self.tick<self.reset_at[r] or self.allow:
            super().propose(r,u,note)


class RecallAgain(Relocation,Wish):
    pass


class ValueAgain(Relocation,Neural):
    pass


def trial(case):
    seed,arm,version = case
    key = f'{arm}-{seed}.npz'
    with np.load(OUT/f'{version}-{key}') as z:
        ids,x,m = z['ids'],z['trace'],z['notes']
    eligible = []
    for r,idx in enumerate(ids):
        e = next(episodes(x[r],m[r].astype(int)),None)
        if not e or not e['hit'] or e['end']+DAY>=WEEK:
            continue
        t = e['t']
        j,q = unpack(m[r,t,1])
        k = e['end']+1
        old = int(x[r,t,j])
        assert old>=0 and old!=q
        eligible.append(dict(seed=seed,arm=arm,version=version,id=idx,row=r,reset=k,j=j,q=q,origin=old,
                             moved=int((x[r,k:k+6,j]!=q).any())))
    if not eligible:
        return []
    cls = ValueAgain if version=='net3' else RecallAgain
    p = cls.load(OUT/f'entry-{key}').select([d['row'] for d in eligible])
    p.__class__ = cls
    p.price = 3
    p.reset_at = BEGIN+np.array([d['reset'] for d in eligible])
    p.which = np.array([d['j']-1 for d in eligible])
    p.dest = np.array([d['q'] for d in eligible])
    p.source_cell = np.array([d['origin'] for d in eligible])
    length = int(p.reset_at.max()-BEGIN+DAY)
    # Both branches replay every step before the intervention.
    from copy import deepcopy
    for allow in (True,False):
        b = deepcopy(p)
        b.allow = allow
        z,meta = b.record(length)
        for i,d in enumerate(eligible):
            r,k,j,q = d['row'],d['reset'],d['j'],d['q']
            np.testing.assert_array_equal(x[r,:k],z[i,:k])
            np.testing.assert_array_equal(m[r,:k],meta[i,:k])
            window = slice(k,k+DAY)
            v = meta[i,window]
            where = v[:,1]==25*(j-1)+q
            recovered = int((z[i,window,j]==q).any())
            if allow:
                d.update(back=recovered,chosen=int(((v[:,0]==START)&where).any()),
                         intended=int(((v[:,0]==HIT)&where).any()))
                assert d['intended']<=d['chosen'] and d['intended']<=recovered
            else:
                assert not (v[:,0]>0).any()
                d.update(plain=recovered)
    print(case,len(eligible),flush=True)
    return eligible


def summarize(rows):
    table = []
    for version,seeds in [('own',BATCHES[:2]),('net3',BATCHES)]:
        for seed in (*seeds,0):
            selected = [r for r in rows if r['version']==version and seed in (0,r['seed'])]
            by = defaultdict(list)
            for r in selected:
                by[r['seed'],r['id']].append(r)
            n,d = np.array([(len(g),sum(r['back']-r['plain'] for r in g)) for g in by.values()]).T
            take = np.random.default_rng([828,seed]).integers(len(by),size=(5000,len(by)))
            lo,hi = np.percentile(100*d[take].sum(1)/n[take].sum(1),[2.5,97.5])
            totals = {k:sum(r[k] for r in selected) for k in ('moved','back','plain','chosen','intended')}
            table.append(dict(version=version,seed=seed,n=n.sum(),**totals,pp=100*d.sum()/n.sum(),lo=lo,hi=hi))
    write('restore-summary',table)


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        jobs = [(s,a,v) for v in ('own','net3') for s in BATCHES if s!=12307 or v=='net3' for a in ARMS]
        result = sum(pool.map(trial,jobs),[])
    write('restore',result)
    summarize(result)
