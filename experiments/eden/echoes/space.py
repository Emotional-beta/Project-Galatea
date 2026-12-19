"""Post-hoc occupancy curves on the same observed lives, including unexpected openings."""
from concurrent.futures import ProcessPoolExecutor

from echo import OUT, RAW, np, w, DAY, mem
from moment import DEST
from outcomes import GROUPS, PEOPLE, pack
from witness import AUDIT, evidence, rebuild, retrieve

LENGTHS = [4,8,10,11,12,13,14,15,16,17,18,19,20,24,32]


def occupancy(task):
    seed,arm,branch=task
    token=w.key(seed,arm)
    scenes=branch=='moment'
    file = AUDIT/(('moment-' if scenes else 'check-')+token)
    with np.load(file) as data:
        pos=data['origin'] if scenes else data['wild']&~data['wind']
        r,t,j,target=[data[k][pos].astype(int) for k in ('r','t','j','target')]
        real=data['actual' if scenes else 'hit'][pos]
    with np.load((DEST if scenes else RAW)/f'run-{token}') as run:
        first,_,hand=evidence(run['note'],run['hand'])
        if scenes:
            valid=run['t']>=mem.H*DAY
            past=run['past'][valid][pos]
            wire=run['wire'][r]
            view=mem.BITS[run['now'][valid][pos],1:3]
        else:
            with np.load(RAW/f'views-{token}') as obs:
                valid=obs['t']>=mem.H*DAY
                past=obs['past'][valid][pos]
                wire=obs['wire'][valid][pos]
                view=mem.BITS[obs['seen'][valid][pos],5:7]
    full=rebuild(first,hand,r,t,112)
    correct=(full==target[:,None]).all(2)
    assert (correct.sum(1)==1).all()
    rank=correct.argmax(1)+1
    score=mem.associates(wire,past,view).max(1)
    result=dict(seed=np.full(len(t),seed),rank=rank)
    for capacity in LENGTHS:
        out=retrieve(full[:,:capacity],j,score)
        if capacity==16:
            np.testing.assert_array_equal(real,out)
        result[str(capacity)]=(out==target).all(1)
    return result


def main():
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for branch in ('main','moment'):
            jobs=[(s,a,branch) for s in PEOPLE for a in w.CFG['arms']]
            parts=list(pool.map(occupancy,jobs))
            for name,seeds in GROUPS.items():
                d=pack([p for p in parts if p['seed'][0] in seeds])
                for k in LENGTHS:
                    stored=d['rank']<=k
                    rate=d[str(k)].mean()
                    rows.append(dict(group=name,branch=branch,slots=k,bytes=70+3*k+int(branch=='moment'),
                        necessary=len(stored),stored=stored.sum(),lost=(~stored).sum(),
                        correct=d[str(k)].sum(),rate=rate,needed_max=d['rank'].max()))
                    if name=='all':
                        print(branch,k,rows[-1]['lost'],rows[-1]['correct'],rows[-1]['needed_max'])
    w.write_csv(OUT/'space.csv',rows)


if __name__=='__main__':
    main()
