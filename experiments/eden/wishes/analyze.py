"""Count by path. Resample entire birth identities, retaining the three arms."""
import csv
from collections import defaultdict
from wish import *

SEEDS = (12908,15311)
WINDOW = 36


def write(name,rows):
    with open(OUT/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(arm,seed):
    key = f'{arm}-{seed}.npz'
    x,m = {},{}
    with np.load(NAT/f'log-{key}') as z:
        ids = z['ids']
        x['natural'] = z['trace'][:,WEEK:]
    for policy in POLICIES:
        with np.load(OUT/f'{policy}-{key}') as z:
            np.testing.assert_array_equal(ids,z['ids'])
            x[policy] = z['trace']
            m[policy] = z['notes'].astype(int)
    return ids,x,m


def episodes(x,m):
    # Only time with a live intention counts. A pending plan at the end
    # of the observation window is not retrospectively scored as a success.
    starts = np.flatnonzero(m[:,0]==START)
    ends = np.flatnonzero(np.isin(m[:,0],[FAIL,HIT]))
    assert len(starts)-len(ends) in (0,1)
    for i,t in enumerate(starts):
        done = i<len(ends)
        end = ends[i] if done else WEEK-1
        assert end>=t and (i+1==len(starts) or end<starts[i+1])
        a = x[t:end+1,5]
        j,q = unpack(m[t,1])
        assert x[t,j]!=q
        assert np.all(m[t:end+1,1][a<=10]==m[t,1])
        hit = m[end,0]==HIT
        assert hit==(x[end,j]==q)
        assert (a<=10).sum()<=LIMIT
        yield dict(t=t,end=end,hit=int(hit),closed=int(done),
                   food=int(np.isin(a,[11,12,14,15]).any()),sleep=int(13 in a),
                   resumed=int(np.any(m[t:end+1,0]==THINK)),
                   push=int(hit and 5<=a[-1]<=8))


def weekly(x,m):
    starts = np.flatnonzero(m[:,0]==START)
    if not len(starts):
        return 0
    return int(np.any((starts//DAY>starts[0]//DAY)&(m[starts,1]==m[starts[0],1])))


def score(arm,seed,idx,x,m):
    a = x['own'][:,5]
    v = m['own']
    ep = list(episodes(x['own'],v))
    d = dict(n=1,starts=len(ep),recalled=(v[:,2]>=0).sum(),routes=(v[:,3]>0).sum(),
             double=(v[:,6]==1).sum(),free=(a<=10).sum(),busy=(v[:,0]>0).sum(),
             actions=((v[:,0]>0)&(a!=10)).sum(),food=((a>10)&(a<16)&(a!=13)).sum(),
             sleeps=(a==13).sum(),alive=int(x['own'][-1,15]),low=int(x['own'][:,6].min()<24),
             oldfree=(x['natural'][:,5]<=10).sum(),oldfood=np.isin(x['natural'][:,5],[11,12,14,15]).sum())
    for b in ('own','flat','incidental'):
        d['repeat_'+b] = weekly(x[b],m[b])
        d['start_'+b] = (m[b][:,0]==START).sum()
    for key in ('closed','hit','foodbreak','sleepbreak','breaks','resumed','backhit','overnight',
                'test','natural','achieve','far','farhit','firsthit','farold','match','ownA','foilA',
                'ownB','foilB','entered','detour','pushed','walkhit','matchhit','replacement'):
        d[key] = 0
    for e in ep:
        d['closed'] += e['closed']
        d['hit'] += e['hit']
        if e['food'] or e['sleep']:
            d['breaks'] += 1
            d['resumed'] += e['resumed']
            d['backhit'] += e['hit']
            d['foodbreak'] += e['food']
            d['sleepbreak'] += e['sleep']
            d['overnight'] += e['sleep']*e['hit']
    info = dict(t=-1,goal=-1,foil=-1)
    if ep and ep[0]['t']+WINDOW<=WEEK:
        first = ep[0]
        t = first['t']
        g = v[t,1]
        alt = v[t,4]
        j,q = unpack(g)
        info.update(t=t,goal=g,foil=alt)
        for b in ('natural','barrier','foil'):
            np.testing.assert_array_equal(x[b][:t],x['own'][:t])
        for b in ('barrier','foil'):
            assert m[b][t,0]==START and m[b][t,2]==g
        assert m['barrier'][t,1]==g
        assert (x['own'][t,1:3]>=0).all()
        def made(b,cell):
            return int((x[b][t:t+WINDOW,j]==cell).any())
        d.update(test=1,natural=made('natural',q),achieve=made('own',q),firsthit=first['hit'])
        p,o = x['own'][t,[0,j]].astype(int)
        if abs(p%5-o%5)+abs(p//5-o//5)>1:
            d.update(far=1,farhit=d['achieve'],farold=d['natural'])
        if alt>=0:
            assert alt!=g and m['foil'][t,1]==alt and unpack(alt)[0]==j
            cell = alt%25
            d.update(match=1,ownA=d['achieve'],foilA=made('foil',q),
                     ownB=made('own',cell),foilB=made('foil',cell))
            other = next(episodes(x['foil'],m['foil']))
            d.update(matchhit=first['hit'],replacement=other['hit'])
        positions = x['own'][t:first['end']+1,0]
        tags = v[t:first['end']+1,0]
        if ((positions[1:]==q)&(positions[:-1]!=q)&(tags[1:]>0)).any():
            b = next(episodes(x['barrier'],m['barrier']))
            loc = x['barrier'][t:b['end']+1,0]
            k = m['barrier'][t:b['end']+1,0]
            assert not ((loc[1:]==q)&(loc[:-1]!=q)&(k[1:]>0)).any()
            d.update(entered=1,detour=b['hit'],pushed=b['push'],walkhit=first['hit'])
    return dict(seed=seed,arm=arm,id=idx,**info,**d)


def summarize(rows):
    totals = []
    intervals = []
    for seed in (*SEEDS,0):
        batch = [r for r in rows if seed in (0,r['seed'])]
        for arm in (*ARMS,'all'):
            subset = [r for r in batch if arm in ('all',r['arm'])]
            totals.append(dict(seed=seed,arm=arm,**{k:sum(int(r[k]) for r in subset)
                            for k in list(rows[0])[6:]}))
        by = defaultdict(list)
        for r in batch:
            by[r['seed'],r['id']].append(r)
        assert all(len(g)==3 for g in by.values())
        take = np.random.default_rng(7201+seed).integers(len(by),size=(5000,len(by)))
        for num,ref,den in [('achieve','natural','test'),('ownA','foilA','match'),
                            ('foilB','ownB','match'),('farhit','farold','far'),
                            ('repeat_own','repeat_flat','n'),('repeat_own','repeat_incidental','n'),
                            ('matchhit','replacement','match'),('detour','walkhit','entered'),
                            ('food','oldfood','n'),('free','oldfree','n')]:
            a,b = np.array([(sum(int(r[num])-int(r[ref]) for r in group),
                             sum(int(r[den]) for r in group)) for group in by.values()]).T
            factor = 10/7 if num in ('food','free') else 100
            dist = factor*a[take].sum(1)/b[take].sum(1)
            low,high = np.percentile(dist,[2.5,97.5])
            intervals.append(dict(seed=seed,contrast=num+'-'+ref,n=b.sum(),
                             difference=round(factor*a.sum()/b.sum(),3),low=round(low,3),high=round(high,3)))
    write('summary',totals)
    write('intervals',intervals)


if __name__=='__main__':
    paths = []
    for seed in SEEDS:
        for arm in ARMS:
            ids,x,m = read(arm,seed)
            for i,idx in enumerate(ids):
                paths.append(score(arm,seed,idx,{k:v[i] for k,v in x.items()},{k:v[i] for k,v in m.items()}))
    write('paths',paths)
    summarize(paths)
