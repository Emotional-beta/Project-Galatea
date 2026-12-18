"""Natural pickup opportunities under long-run schedules; paired pause-cost test."""
from balance_probe import ARMS,HERE,OUT,START,LIMIT,SEED,Branch,np,csv,pickup,outcome
from time import monotonic,sleep
import argparse

MODES = ('steady','both','bothRest','bothPause')
FIELDS = ('continuous','food','bite','sleep','interrupted','done24','done72',
          'back','recovered','low','low_minutes','minimum','death12','next_bite')


def source(mode,arm):
    name = mode if mode=='steady' else mode+'-b0500'
    return tuple(OUT/f'{kind}-{name}-{arm}-{SEED}.npz' for kind in ('day7','log'))


def trial(mode,arm,extra=False):
    day,log = source(mode,arm)
    b = Branch.load(day)
    with np.load(log) as z:
        ids = z['ids']
        x = z['trace']
    np.testing.assert_array_equal(ids,b.ids)
    assert b.tick==START and b.mode=='steady'
    settings = (b.burn,b.stride,b.retuned,b.sleep_tau,b.stop_cost)
    assert settings==((1.,1,False,4.2,0.) if mode=='steady' else
                      (.5,8,True,4.2 if mode=='both' else 3.5,.1 if mode=='bothPause' else 0.))
    episodes = [pickup(row,idx) for row,idx in zip(x,ids)]
    on = np.array([d['take']+1 if m else x.shape[1] for d,m in episodes])
    n = len(ids)
    idx = np.arange(n)
    goals = np.array([d.get('goal',-5) for d,m in episodes])
    items = np.array([d.get('item',1)-1 for d,m in episodes])
    b.cases = [(d,(m,None),'keep') for d,m in episodes]
    b.last = np.full(n,-2)
    b.paths = [() for _ in ids]
    b.thinks = np.zeros(n,int)
    finished = np.zeros(n,bool)
    logs = np.empty((n,LIMIT,16),'f')
    if extra:
        assert mode=='bothRest'
    for tick in range(START,on[on<x.shape[1]].max()+LIMIT):
        observe = (tick>=on)&(tick<on+LIMIT)
        working = observe&~finished
        b.onset = np.where(working,tick,10**6)
        if extra:
            b.stop_cost = np.where(working,.1,0.)
        rec = b.step()
        np.testing.assert_allclose(rec[tick<on],x[tick<on,tick],atol=1e-5,rtol=0)
        logs[observe,tick-on[observe]] = rec[observe]
        # After completion, restore free choices for the rest of the safety window.
        finished |= working&(b.y.obj[idx,items]==goals)
    np.testing.assert_allclose(b.y.energy,b.startE+b.totalgain-b.spill-b.spent,atol=1e-7,rtol=0)
    label = 'restSwitch' if extra else mode
    for i,(d,m) in enumerate(episodes):
        row = dict(mode=label,arm=arm,id=int(ids[i]),eligible=int(m is not None),**d)
        if m:
            obs = logs[i]
            row.update(outcome(obs,d['item'],d['goal']))
            e = obs[:,6]
            low = (e<24)&(obs[:,15]>0)
            bites = np.flatnonzero(np.isin(obs[:,5],[11,12]))
            row.update(low=int(low.any()),low_minutes=int(low.sum()*10),
                       minimum=float(e.min()),death12=int(not obs[-1,15]),
                       next_bite=int(bites[0]+1) if bites.size else LIMIT)
            assert row['done72']==finished[i]
        yield row
    print(label,arm,int((on<x.shape[1]).sum()),flush=True)


def summary(rows):
    ref = sorted([r for r in rows if r['mode']=='bothRest'],key=lambda r:(r['id'],r['arm']))
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = sorted([r for r in rows if r['mode']==mode],key=lambda r:(r['id'],r['arm']))
        assert len(group)==768 and len({r['id'] for r in group})==256
        valid = np.array([r['eligible'] for r in group],bool)
        if mode=='restSwitch':
            assert len(ref)==len(group)
            for a,b in zip(ref,group):
                for k in ('arm','id','eligible','take','item','goal','path','energy'):
                    assert a.get(k)==b.get(k)
            draws = np.random.default_rng(SEED).integers(256,size=(2000,256))
            den = valid.reshape(-1,3).sum(1)[draws].sum(1)
        for field in FIELDS:
            values = np.array([r.get(field,0) for r in group])
            result = dict(mode=mode,field=field,n=len(group),planned=int(valid.sum()),
                          total=values.sum(),mean_planned=values[valid].mean(),
                          mean_all=values.mean() if field not in ('minimum','next_bite','low_minutes') else '')
            if mode=='restSwitch':
                delta = values-np.array([r.get(field,0) for r in ref])
                samples = delta.reshape(-1,3).sum(1)[draws].sum(1)/den
                lo,hi = np.quantile(samples,[.025,.975])
                result.update(change=delta[valid].mean(),low95=lo,high95=hi,
                              up=(delta>0).sum(),down=(delta<0).sum())
            yield result


def save(kind,rows):
    with (HERE/'results'/f'long-balance-{kind}.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0,help='seconds to wait for new run files')
    args = parser.parse_args()
    rows = []
    for mode in MODES:
        for arm in ARMS:
            until = monotonic()+args.wait
            for path in source(mode,arm):
                while not path.is_file() and monotonic()<until:
                    sleep(3)
                if not path.is_file():
                    raise FileNotFoundError(path)
            rows.extend(trial(mode,arm))
            if mode=='bothRest':
                rows.extend(trial(mode,arm,True))
        save('episodes',rows)
        save('summary',list(summary(rows)))
