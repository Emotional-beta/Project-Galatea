"""No guided tours. Learn a local predictor only where the walker happens to be."""
from concurrent.futures import ProcessPoolExecutor
import sys
from place_report import GROUPS, read
from learn import (CFG, ROOT, OLD, RNG, LOSS, DAY, Garden, np, update,
                   predictions, layout, cases, write_csv)
from visits import walk, stats

OUT=ROOT/'incidental'


def record(p,code):
    pos=p.y.pos
    location=(pos[:,None]==p.sites[:,:2])
    outside=~location.any(1)
    hit=(code>0)&outside
    feature=np.zeros((len(code),2,4))
    for j in (0,1):
        feature[:,j,2:]=location
        feature[:,j,0]=(code==1)&(outside|location[:,j])
        feature[:,j,1]=(code==2)&outside
        p.encounters[:,j]+=location[:,j]&(code==1)
        p.visits[:,j]+=location[:,j]&(code>=0)
    feature[code<0]=0
    p.weights=update(p.weights,feature,hit[:,None]*LOSS)
    p.y.energy[hit]-=LOSS
    p.spent[hit]+=LOSS
    assert (p.y.energy>0).all()
    return hit


def run(pair):
    seed,arm=pair
    key=f'{arm}-{seed}.npz'
    src=ROOT/'birth' if seed==26227 else OLD
    p=Garden.load(src/f'end-{key}')
    p.sites=layout(p)
    n=len(p.ids)
    p.encounters=np.zeros((n,2),int)
    p.visits=p.encounters.copy()
    p.weights=np.zeros((n,2,4))
    weather=np.stack([np.random.default_rng([RNG,741,seed,int(i)]).random(7*DAY) for i in p.ids])
    z=np.empty((n,DAY*7,18),dtype='f')
    for t in range(7*DAY):
        trace=p.step()
        code=np.where(trace[:,5]>10,-1,np.where(weather[:,t]<.08,1,np.where(weather[:,t]<.12,2,0)))
        hit=record(p,code)
        trace[:,6]=p.y.energy
        z[:,t,:16]=trace
        z[:,t,16]=code
        z[:,t,17]=hit*LOSS
    np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent,atol=1e-7,rtol=0)
    assert (p.tick==58*DAY) and p.alive.all()
    OUT.mkdir(exist_ok=True,parents=True)
    p.save(OUT/f'end-{key}')
    archive=dict(trace=z,ids=p.ids)
    draw=np.stack([np.random.default_rng([RNG,int(i),seed,703]).gumbel(size=(CFG['free_days']*DAY//12,3))
                   for i in p.ids])
    data=dict(seed=np.repeat(seed,n),arm=np.repeat(arm,n),id=p.ids,
              extra=z[:,:,17].sum(1),floor=z[:,:,6].min(1),
              meals=np.isin(z[:,:,5],[11,12]).sum(1)/7,
              sleep=(z[:,:,5]==13).sum(1)*10/7,
              food=np.isin(z[:,:,5],[11,12,14,15]).sum(1)*10/7)
    risk=predictions(p.weights)
    for j in (0,1):
        route=walk(p,j,True,False,draw)
        archive[f'warning{j}']=route
        data[f'visits{j}']=p.visits[:,j]
        data[f'examples{j}']=p.encounters[:,j]
        data[f'suppression{j}']=risk[:,j,1-j]-risk[:,j,j]
        for s,k in ((j,'x'),(1-j,'y')):
            data[f'hit{k}{j}']=stats(p,route,s)['hit'].astype(int)
    untouched=~p.encounters.any(1)
    np.testing.assert_array_equal(archive['warning0'][untouched],archive['warning1'][untouched])
    np.savez_compressed(OUT/f'life-{key}',**archive)
    write_csv(OUT/f'paths-{arm}-{seed}.csv',[{k:v[i] for k,v in data.items()} for i in p.y.r])
    print(seed,arm,n,flush=True)


def aggregate():
    rows=[]
    for label,seeds in GROUPS.items():
        records=[r for s,arm in cases(seeds) for r in read(OUT/f'paths-{arm}-{s}.csv')]
        keys=sorted(set((r['seed'],r['id']) for r in records))
        index={k:i for i,k in enumerate(keys)}
        birth=np.array([index[r['seed'],r['id']] for r in records for _ in (0,1)])
        def field(name):
            return np.array([float(r[name+str(j)]) for r in records for j in (0,1)])
        examples=field('examples')
        delta=field('hitx')-field('hity')
        rng=np.random.default_rng(RNG)
        samples=rng.integers(len(keys),size=(5000,len(keys)))
        for sub,ok in [('all',examples>=0),('exposed',examples>0),('unexposed',examples==0)]:
            if not ok.any():
                continue
            sums=np.bincount(birth[ok],weights=delta[ok],minlength=len(keys))
            counts=np.bincount(birth[ok],minlength=len(keys))
            d=counts[samples].sum(1)
            vals=sums[samples].sum(1)
            lo,hi=np.percentile(vals[d>0]/d[d>0],[2.5,97.5])
            row=dict(group=label,subset=sub,paths=len(records),paired_views=int(ok.sum()),
                     births=int((counts>0).sum()),six_or_more=int((examples[ok]>=6).sum()),
                     zero_visits=int((field('visits')[ok]==0).sum()),diff=delta[ok].mean(),lower=lo,upper=hi)
            for name in ('examples','visits','hitx','hity','suppression'):
                row[name]=field(name)[ok].mean()
            for name in ('extra','sleep','food','meals','floor'):
                v=np.repeat([float(r[name]) for r in records],2)[ok]
                row[name]=np.min(v) if name=='floor' else v.mean()
            rows.append(row)
    write_csv(OUT/'summary.csv',rows)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,cases(list(map(int,sys.argv[1:] or CFG['seeds'])))))
    if not sys.argv[1:]:
        aggregate()
