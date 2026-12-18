"""Matched burn rates from the very same pickup in each steady branch."""
from return_probe import (ARMS,DAY,OUT,HERE,START,END,Days,Branch,Model,search,
                          Counter,np,csv)

SEED = 15311
RATES = (1.,.5,.25)
LIMIT = 72
FIELDS = ('food','bite','sleep','interrupted','continuous','done24','done72',
          'recovered','back','death','food_first','sleep_first')


def pickup(x,idx):
    """Eligibility uses only the prefix through the moment of taking the item."""
    a = x[:,5].astype(int)
    takes = np.flatnonzero(a[START:END]==9)+START
    for u in takes:
        j = 1 if x[u,1]<0 else 2
        assert x[u,j]==-1
        land = (x[1:u,j]!=x[:u-1,j])&(x[1:u,j]>=0)&(a[1:u]<=10)
        counts = Counter(x[1:u,j][land].astype(int).tolist())
        if not counts:
            continue
        rng = np.random.default_rng([8821,SEED,int(idx),int(u)])
        w = np.array(list(counts.values()))**(-.5)
        q = int(rng.choice(list(counts),p=w/w.sum()))
        # The forecast must be reachable according to the individual's model.
        # No access to actual delivery, interruptions or later body states.
        records = [(tuple(x[k-1,:3].astype(int).tolist()),4 if a[k]==9 else a[k],
                    tuple(x[k,:3].astype(int).tolist()))
                   for k in np.flatnonzero(a[:u+1]<=10)[-256:] if k]
        m = Model(records,'count')
        path = search(m,records[-1][2],j,q,False)
        if path:
            return dict(take=int(u),item=j,goal=q,seen=counts[q],energy=x[u,6],
                        steps=len(path),path=' '.join(map(str,path))),m
    return dict(reason='no_plan' if len(takes) else 'no_pickup'),None


def outcome(trace,item,q):
    # Count non-yard time only while an intention is still outstanding.
    hit = np.flatnonzero(trace[:,item]==q)
    stop = int(hit[0]+1) if len(hit) else LIMIT
    actions = trace[:stop,5]
    food = np.isin(actions,[11,12,14,15])
    sleep = actions==13
    breaks = np.flatnonzero(food|sleep)
    interrupted = len(breaks)>0
    done = len(hit)>0
    back = interrupted and np.any(actions[breaks[0]+1:]<=10)
    row = dict(food=food.any(),bite=np.isin(actions,[11,12]).any(),sleep=sleep.any(),
               interrupted=interrupted,continuous=done and not interrupted,
               done24=done and stop<=24,done72=done,recovered=done and interrupted,
               back=back,death=not trace[stop-1,15],
               food_first=interrupted and food[breaks[0]],
               sleep_first=interrupted and sleep[breaks[0]])
    return dict(**{k:int(v) for k,v in row.items()},duration=stop,
                first_break=int(breaks[0]+1) if interrupted else '',
                finish=stop if done else '')


def trial(arm):
    with np.load(OUT/f'log-steady-{arm}-{SEED}.npz') as z:
        x,ids = z['trace'],z['ids']
    episodes = [pickup(row,idx) for row,idx in zip(x,ids)]
    on = np.array([d['take']+1 if m else len(row) for (d,m),row in zip(episodes,x)])
    n = len(ids)
    active = np.flatnonzero(on<len(x[0]))
    last_tick = on[active].max()+LIMIT
    for burn in RATES:
        b = Branch.load(OUT/f'day7-steady-{arm}-{SEED}.npz')
        assert b.tick==START and hasattr(b,'burn')
        np.testing.assert_array_equal(b.ids,ids)
        b.cases = [(d,(m,None),'keep') for d,m in episodes]
        b.last = np.full(n,-2)
        b.paths = [() for _ in ids]
        b.thinks = np.zeros(n,int)
        logs = np.empty((n,LIMIT,16),'f')
        for tick in range(START,last_tick):
            valid = (tick>=on)&(tick<on+LIMIT)
            # Extend the original probe window to include a full sleep episode.
            b.onset = np.where(valid,tick,10**6)
            b.burn = np.where(valid,burn,1.)
            before = b.y.energy.copy()
            alive = b.alive.copy()
            rec = b.step()
            expected = np.clip(before+rec[:,12]-b.burn*alive,0,96)
            np.testing.assert_allclose(rec[:,6],expected,atol=1e-6,rtol=0)
            np.testing.assert_allclose(rec[tick<on],x[tick<on,tick],atol=1e-5,rtol=0)
            logs[valid,tick-on[valid]] = rec[valid]
        for i,(d,m) in enumerate(episodes):
            row = dict(arm=arm,id=int(ids[i]),burn=burn,eligible=int(m is not None),**d)
            if m:
                row.update(outcome(logs[i],d['item'],d['goal']))
            yield row
        print(arm,burn,len(active),flush=True)


def summary(rows):
    # Per-identity totals retain partial triples. A resample reweights the ratio.
    reference = [r for r in rows if r['burn']==1.]
    ids = sorted({r['id'] for r in reference})
    assert len(ids)==256
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0,len(ids),(2000,len(ids)))
    for rate in RATES:
        subset = [r for r in rows if r['burn']==rate]
        pairs = sorted(zip(reference,subset),key=lambda p:(p[0]['id'],p[0]['arm']))
        assert all((a['id'],a['arm'],a.get('take'),a.get('path'),a.get('goal'))==
                   (b['id'],b['arm'],b.get('take'),b.get('path'),b.get('goal')) for a,b in pairs)
        den = np.array([a['eligible'] for a,b in pairs]).reshape(-1,3).sum(1)
        for field in FIELDS:
            values = np.array([[a.get(field,0),b.get(field,0)] for a,b in pairs])
            diff = (values[:,1]-values[:,0]).reshape(-1,3).sum(1)
            samples = diff[pick].sum(1)/den[pick].sum(1)
            lo,hi = np.quantile(samples,[.025,.975])
            yield dict(burn=rate,field=field,n=den.sum(),identities=(den>0).sum(),
                       count=values[:,1].sum(),percent=100*values[:,1].sum()/den.sum(),
                       pp=100*diff.sum()/den.sum(),low=100*lo,high=100*hi)


def save(name,rows):
    with (HERE/'results'/f'balance-{name}.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    rows = [row for arm in ARMS for row in trial(arm)]
    save('episodes',rows)
    save('paired',list(summary(rows)))
