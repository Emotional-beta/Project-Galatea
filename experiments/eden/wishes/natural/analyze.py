"""Observer only. Each delivery crosses cells and ends at a basket."""
from collections import Counter, defaultdict
import csv
from simulate import OUT, CASES, WEEK, Days, DAY, np


def entries(start, x):
    events = []
    for obj in range(2):
        pos = x[:,1+obj]
        cell = start[obj]
        for t in np.flatnonzero((pos>=0) & (pos!=np.r_[start[obj],pos[:-1]])):
            if cell>=0 and pos[t]!=cell and 4<=x[t,5]<=8:
                if pos[t] in x[t,3:5]:
                    events.append((int(t), obj, int(pos[t]==x[t,4])))
            cell = pos[t]
    return sorted(events)


def observe(case):
    arm,seed = case
    key = f'{arm}-{seed}.npz'
    with np.load(OUT/f'log-{key}') as z, np.load(OUT/f'swap-{key}') as alt:
        x, ids, start, swap = z['trace'], z['ids'], z['start'], alt['trace']
        np.testing.assert_array_equal(ids,alt['ids'])
    assert x.shape==(len(ids),2*WEEK,16) and swap.shape==(len(ids),WEEK,6)
    end = Days.load(OUT/f'end-{key}')
    assert end.tick==44*DAY and x[:,:,-1].all()
    np.testing.assert_array_equal(end.ids,ids)
    np.testing.assert_array_equal(end.y.obj,x[:,-1,1:3])
    np.testing.assert_array_equal(swap[:,:,3:5],x[:,WEEK:,4:2:-1])
    for i, who in enumerate(ids):
        log = x[i,:,:6].astype(int)
        pre = entries(start[i],log[:WEEK])
        counts = Counter((o,c) for t,o,c in reversed(pre))
        (obj,color), total = counts.most_common(1)[0] if counts else ((None,None),0)
        row = dict(seed=seed,arm=arm,id=int(who),red=int(log[0,3]),entries=len(pre),
                   top=total,obj=None,color=None,last=None,plain=None,swap=None,
                   plain_tick=None,swap_tick=None)
        if total>=2:
            row.update(obj=obj,color=color,last=next(c for _,o,c in reversed(pre) if o==obj))
            for branch, path in [('plain',log),('swap',np.concatenate([log[:WEEK],swap[i]]))]:
                t,c = next(((t,c) for t,o,c in entries(start[i],path) if t>=WEEK and o==obj),(None,-1))
                row[branch],row[branch+'_tick'] = c,t
        yield row


def summarize(rows,branch):
    candidates = [r for r in rows if r['top']>=2]
    n = len(candidates)
    groups = defaultdict(list)
    pairs = {r['id']:[0,0] for r in rows}
    same = different = recent = 0
    for r in candidates:
        c = r[branch]
        groups[r['arm'],r['obj'],r['red']].append(r)
        hit = int(c==r['color'])
        miss = int(c==1-r['color'])
        same += hit
        different += miss
        recent += int(c==(r['last'] ^ int(branch=='swap')))
        pair = pairs[r['id']]
        pair[0] += hit-miss
        pair[1] += 1
    expected = sum(sum(a[branch]==b['color'] for a in g for b in g)/len(g) for g in groups.values())
    low = high = None
    if n and len(pairs)>1:
        data = np.array(list(pairs.values()))
        idx = np.random.default_rng(23079).integers(len(data),size=(5000,len(data)))
        num,den = data[idx].sum(1).T
        low,high = np.percentile(num[den>0]/den[den>0],[2.5,97.5])
    return dict(seed=rows[0]['seed'],branch=branch,paths=len(rows),candidate=n,none=len(rows)-n,
                same=same,other=different,absent=n-same-different,recent=recent,shuffle_expected=expected,
                delta=(same-different)/n if n else None,low=low,high=high)


def write(name,rows):
    with open(OUT/name,'w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    rows = [r for case in CASES for r in observe(case)]
    write('paths.csv',rows)
    write('summary.csv',[summarize([r for r in rows if r['seed']==seed],b)
                         for seed in (12908,15311,12301) for b in ('plain','swap')])
