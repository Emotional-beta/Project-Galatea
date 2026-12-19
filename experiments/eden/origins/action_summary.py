"""Summarise the separate, paired action probes. No intervention on main saves."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from world import OUT, GROUPS, CFG, np, key, DAY, write_csv
from transfer import ARMS, FORK


def paths(seed,arm):
    with np.load(FORK/key(seed,arm)) as src:
        v={k:src[k] for k in src.files if not k.endswith('trace')}
    for i,t in enumerate(v['time']):
        opt=v['options'][i]
        valid=t>=0
        j=v['where'][i]
        k=v['release'][i]
        day=t//DAY
        later=day+v['delay'][i]
        eligible=valid and k in opt
        row=dict(seed=seed,id=v['ids'][i],arm=arm,slot=t,site=j,day=227+day if valid else '',
                 side1=opt[0],side2=opt[1],release=k,delay=v['delay'][i],margin=v['margin'][i],
                 opportunity=int(valid),eligible=int(eligible))
        for branch in ARMS:
            act=-1
            bloom=seen=False
            if valid:
                note=v[branch+'_note'][i,t]
                np.testing.assert_array_equal(note[1:3],opt)
                act=note[3]
                if branch=='tie':
                    assert act==v['natural'][i]
                assert act in opt and note[0]==j
                bloom=v[branch+'_bloom'][i,later,j]==1
                seen=v[branch+'_sight'][i,later,j]>=0
                tail=v[branch+'_note'][i,t:(day+1)*DAY]
                assert bloom==bool(((tail[:,0]==j)&(tail[:,3]==k)).any())
            row.update({branch+'_act':act,branch+'_release':int(act==k),branch+'_opened':int(bloom),
                        branch+'_seen':int(seen and bloom)})
        yield row


def summarize(group,rows):
    cluster,ix=np.unique([(r['seed'],r['id']) for r in rows],axis=0,return_inverse=True)
    ix=ix.ravel()
    n=len(cluster)
    take=np.random.default_rng(CFG['seed']).multinomial(n,np.full(n,1/n),CFG['resamples'])
    field=lambda k:np.array([r[k] for r in rows])
    for name in ('eligible','opportunity'):
        valid=field(name)==1
        sub=ix[valid]
        if not len(sub):
            continue
        denom=take@np.bincount(sub,minlength=n)
        for outcome in ('release','opened','seen'):
            x,y,z=[field(k+'_'+outcome)[valid] for k in ARMS]
            r=dict(group=group,subset=name,outcome=outcome,paths=len(rows),total=len(x),
                   tie=x.sum(),open=y.sum(),avoid=z.sum(),natural_rate=x.mean(),open_rate=y.mean(),avoid_rate=z.mean())
            for label,diff in [('vs_tie',y-x),('vs_avoid',y-z)]:
                num=take@np.bincount(sub,weights=diff,minlength=n)
                ci=np.percentile(num[denom>0]/denom[denom>0],[2.5,97.5]) if n>1 else ('','')
                r.update({label:diff.mean(),label+'_low':ci[0],label+'_high':ci[1]})
            yield r


if __name__=='__main__':
    data=[]
    stats=[]
    for group,seeds in GROUPS.items():
        rows=[r for s in seeds for a in CFG['arms'] for r in paths(s,a)]
        data.extend(rows)
        stats.extend(summarize(group,rows))
    write_csv(OUT/'action_paths.csv',data)
    write_csv(OUT/'actions.csv',stats)
