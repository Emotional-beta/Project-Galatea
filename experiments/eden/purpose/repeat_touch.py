"""Fresh adult trajectories on the same child states. Each person is one cluster.
Primary descriptive contrast: original versus substitute, paired difference in
(old color minus old site) in the swapped, centered, one-hour probe.
"""
from touch import Touch, interval, write
from probe import *


def one(pair):
    seed,rep=pair
    otherseed=seed+100000*rep
    data={}
    for arm in ARMS:
        p=Touch(seed,arm)
        rng=stream(otherseed,0)
        p.obj=rng.permuted(np.tile([6,8],(N,1)),axis=1)
        p.bin=rng.permuted(np.tile([10,14],(N,1)),axis=1)
        pre=p.run(otherseed,0,480)
        c,ok,top=candidate(pre)
        p.bin=p.bin[:,::-1].copy()
        p.pos[:]=12
        p.obj[:]=1
        p.obj[p.r,c//2]=-1
        q=deepcopy(p)
        q.obj=q.obj[:,::-1].copy()
        a=p.run(otherseed,480,620)
        rng=stream(otherseed,490)
        log=[]
        q.energy+=24
        q.diet+=1
        q.at+=600
        q.energy-=1
        for k in range(120):
            draw=rng.random((N,3))
            draw[:,2]=1-draw[:,2]
            if (k+1)%20==0:q.energy-=1
            log.append(q.step(draw))
        alt=np.stack(log,1)
        for key,x in dict(c=c,ok=ok,original=next_basket(a,c),other=next_basket(alt,c^2)).items():
            data[arm+'_'+key]=x
    np.savez_compressed(OUT/f'fresh-{seed}-{rep}.npz',**data)
    print(seed,rep,flush=True)


def report():
    rows=[]
    for arm in ARMS:
        for label,reps in [('initial',[0]),('fresh',[1,2,3])]:
            person=[]
            for seed in SEEDS:
                measurements=[]
                for rep in reps:
                    name=f'fresh-{seed}-{rep}' if rep else f'touch-{seed}'
                    with np.load(OUT/f'{name}.npz') as z:
                        ok=z[arm+'_ok']
                        k=z[arm+'_c']%2
                        a=z[arm+'_original']
                        b=z[arm+'_other']
                    measurements.append(np.column_stack([ok,a==k,a==1-k,b==k,b==1-k])*ok[:,None])
                person.append(np.sum(measurements,axis=0))
            d=np.concatenate(person)
            n,x,y,u,v=d.sum(0)
            def ci(values,prefix):
                m=values.sum()/n
                resid=values-m*d[:,0]
                width=1.96*resid.std(ddof=1)*np.sqrt(len(d))/n
                return {prefix:100*m,prefix+'_lo':100*(m-width),prefix+'_hi':100*(m+width)}
            rows.append(dict(arm=arm,group=label,n=n,persons=(d[:,0]>0).sum(),
              orig_color=x/n,orig_site=y/n,other_color=u/n,other_site=v/n,
              **ci(d[:,1]-d[:,3],'hit'),**ci(d[:,1]-d[:,2]-d[:,3]+d[:,4],'specific'),
              **ci(d[:,1]+d[:,2]-d[:,3]-d[:,4],'any')))
    write('fresh',rows)


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(one,[(s,r) for r in (1,2,3) for s in SEEDS]))
    report()
