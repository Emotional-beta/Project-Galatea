"""Compare two fixed destinations from exactly the same end-of-week state."""
from analyze import write, Counter, np, OUT, CASES, WEEK
from yard import D


def drops(start,x):
    events = []
    for obj in range(2):
        pos = x[:,obj+1]
        cell = start[obj]
        for t in np.flatnonzero((pos>=0)&(pos!=np.r_[cell,pos[:-1]])):
            here,a = x[t,0],x[t,5]
            if cell>=0 and pos[t]!=cell and 4<=a<=8:
                intended = here if a==4 else D[here,a-5]
                if intended==pos[t]:
                    events.append((int(t),obj,int(pos[t])))
            cell = pos[t]
    return sorted(events)


def distance(a,b):
    return abs(a%5-b%5)+abs(a//5-b//5)


def pair(pre,state):
    counts = Counter((o,c) for t,o,c in reversed(pre))
    person = state[0]
    landmarks = state[[3,4,10,11]]
    def match(c):
        region = 'basket' if c in landmarks[:2] else 'tree' if c in landmarks[2:] else 'water' if c>=20 else 'land'
        return region, int((D[c]!=c).sum()), distance(c,person),distance(c,item)

    for (obj,hi),count in counts.most_common():
        if count<2:
            break
        item = state[obj+1] if state[obj+1]>=0 else person
        choices = [c for c in range(25) if c not in (2,7) and
                   counts[obj,c]<count and match(c)==match(hi)]
        if choices:
            lo = min(choices,key=lambda c:(counts[obj,c],sum(abs(distance(hi,z)-distance(c,z)) for z in landmarks),c))
            return obj,hi,lo,count,counts[obj,lo]
    return (None,)*5


def observe(case):
    arm,seed = case
    key = f'{arm}-{seed}.npz'
    with np.load(OUT/f'log-{key}') as z, np.load(OUT/f'memory-{key}') as alt:
        x, ids, start = z['trace'].astype(int), z['ids'], z['start']
        changed, swap = alt['changed'],alt['trace']
        np.testing.assert_array_equal(ids,alt['ids'])
    for i, who in enumerate(ids):
        early = x[i,:WEEK]
        pre = drops(start[i],early)
        obj,hi,lo,a,b = pair(pre,early[-1])
        repeat = max(Counter((o,c) for t,o,c in pre).values(),default=0)>=2
        row = dict(seed=seed,arm=arm,id=int(who),repeat=int(repeat),changed=int(changed[i]),
                   obj=obj,hi=hi,lo=lo,hi_count=a,lo_count=b)
        for name,late in [('plain',x[i,WEEK:,:6]),('memory',swap[i])]:
            first = high = low = None
            if obj is not None:
                log = np.concatenate([early[:,:6],late])
                cells = [c for t,o,c in drops(start[i],log) if t>=WEEK and o==obj]
                first = cells[0] if cells else -1
                high,low = int(hi in cells),int(lo in cells)
            row.update({name:first,name+'_hi':high,name+'_lo':low})
        yield row


def report(rows,metric):
    data = {r['id']:[0,0] for r in rows}
    counts = Counter()
    for r in rows:
        if r['obj'] is None:
            continue
        pair = data[r['id']]
        pair[1] += 1
        for branch,sign in [('plain',1),('memory',-1)]:
            for site,factor in [('hi',1),('lo',-1)]:
                hit = int(r[branch]==r[site]) if metric=='first' else r[branch+'_'+site]
                counts[branch+'_'+site] += hit
                pair[0] += sign*factor*hit
            counts[branch+'_absent'] += int(r[branch]==-1)
        counts['changed'] += r['changed']
    values = np.array(list(data.values()))
    idx = np.random.default_rng(3223).integers(len(values),size=(5000,len(values)))
    num,den = values[idx].sum(1).T
    low,high = np.percentile(num[den>0]/den[den>0],[2.5,97.5])
    return dict(seed=rows[0]['seed'],metric=metric,total=len(rows),repeat=sum(r['repeat'] for r in rows),
                matched=values[:,1].sum(),**counts,delta=values[:,0].sum()/values[:,1].sum(),low=low,high=high)


if __name__ == '__main__':
    paths = [r for case in CASES if case[1]!=12301 for r in observe(case)]
    write('place-paths.csv',paths)
    write('place-summary.csv',[report([r for r in paths if r['seed']==seed],metric)
                              for seed in (12908,15311) for metric in ('first','week')])
