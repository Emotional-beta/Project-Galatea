"""Post hoc: did a plant ever come back within reach during bloom?"""
from meadow import GROUPS, CFG, RAW, OUT, np, key, DAY, write_csv


def visits(group, seed, arm):
    with np.load(RAW/f'early-{key(seed,arm)}') as a, np.load(RAW/f'keep-{key(seed,arm)}') as b:
        notes = np.concatenate([f['note'] for f in (a,b)],axis=1)
        blooms = np.concatenate([f['state'][...,0] for f in (a,b)],axis=1)%10==4
        ids = a['ids']
    for i, who in enumerate(ids):
        site, x, y, hand, signal = notes[i].T
        for j in range(4):
            bed = (site==j)&((x==0)|(y==0))
            contact = bed&(hand==0)
            ticks = np.flatnonzero(contact)
            if not len(ticks):
                assert not blooms[i,:,j].any()
                continue
            starts = np.flatnonzero(np.diff(blooms[i,:,j].astype(int),prepend=0)==1)
            # A bloom lasts exactly 72 ticks, except for right-censoring at the end.
            assert (starts+72<=len(site)).all()
            accessible = sum(bed[t:t+72].any() for t in starts)
            touched = sum(contact[t:t+72].any() for t in starts)
            yield dict(group=group,seed=seed,id=who,arm=arm,patch=j,first=ticks[0],last=ticks[-1],
                       days=len(np.unique(ticks//DAY)),contacts=len(ticks),blooms=len(starts),
                       reachable_blooms=accessible,touched_blooms=touched)


if __name__=='__main__':
    rows = [row for g,seeds in GROUPS.items() for s in seeds for arm in CFG['arms'] for row in visits(g,s,arm)]
    write_csv(OUT/'visits.csv',rows)
    for name in ('all','old','26606','12301'):
        for remote in (False, True):
            d=[r for r in rows if (r['patch']>=2)==remote and
               (r['group']!='12301' if name=='all' else r['group']==name)]
            print(name,'far' if remote else 'near',len(d),sum(r['days']>1 for r in d),
                  [sum(r[k] for r in d) for k in ('blooms','reachable_blooms','touched_blooms')])
    print([r for r in rows if r['group']=='12301' and r['arm']=='stable'])
