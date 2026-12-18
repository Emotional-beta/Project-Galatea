"""Post hoc: change the carried item and compare choices through the first release."""
from summarize_j import write
from probe import *


def compare(seed):
    rows=[]
    for arm in ARMS:
        p=Yard(seed,arm)
        pre=p.run(seed,0,480)
        c,ok,_=candidate(pre)
        p.pos[:]=12
        p.obj[:]=1
        p.obj[p.r,c//2]=-1
        p.bin=p.bin[:,::-1].copy()
        q=deepcopy(p)
        q.obj=q.obj[:,::-1].copy()
        a=p.run(seed,480,620)
        b=q.run(seed,480,620)
        with np.load(OUT/f'probe-{seed}.npz') as z:
            np.testing.assert_array_equal(next_basket(a,c),z[arm+'_free_1'])
        released=(a[:,:,5]==4)
        t=np.where(released.any(1),released.argmax(1),119)
        diff=(a[:,:,5]!=b[:,:,5])|(a[:,:,0]!=b[:,:,0])
        changed=(diff&(np.arange(120)<=t[:,None])).any(1)
        rows.append(dict(arm=arm,seed=seed,n=ok.sum(),release=(ok&released.any(1)).sum(),changed=(ok&changed).sum()))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows=sum(pool.map(compare,SEEDS),[])
    write('identity',rows)
    for arm in ARMS:
        print(arm,*(sum(x[k] for x in rows if x['arm']==arm) for k in ('n','release','changed')))
