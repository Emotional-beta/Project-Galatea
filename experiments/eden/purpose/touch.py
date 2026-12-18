"""Exploratory sensory change. Condition the existing local history on what is in hand."""
from summarize_j import interval, write
from probe import *


class Touch(Yard):
    def __init__(self,seed,arm):
        super().__init__(seed,arm)
        self.memory=np.zeros((N,3,5,4))

    def step(self,draw,control=False,guide=None):
        # 0 empty, 1 stone, 2 block. No extra value or object-specific target.
        context=(self.obj[:,0]<0).astype(int)+2*(self.obj[:,1]<0)
        self.hist[:,:5]=self.memory[self.r,context]
        log=super().step(draw,control,guide)
        self.memory[self.r,context]=self.hist[:,:5]
        return log


def collect(seed):
    data={}
    for arm in ARMS:
        p=Touch(seed,arm)
        pre=p.run(seed,0,480)
        c,ok,top=candidate(pre)
        b=deepcopy(p)
        old=b.run(seed,480,960)
        p.bin=p.bin[:,::-1].copy()
        b=deepcopy(p)
        swap=b.run(seed,480,960)
        p.pos[:]=12
        p.obj[:]=1
        p.obj[p.r,c//2]=-1
        q=deepcopy(p)
        q.obj=q.obj[:,::-1].copy()
        a=p.run(seed,480,620)
        # Mirror only the random tie between two equally near items, preserving physical choice.
        rng=stream(seed,490)
        log=[]
        for _ in range(120):
            draw=rng.random((N,3))
            draw[:,2]=1-draw[:,2]
            log.append(q.step(draw))
        alt=np.stack(log,1)
        release=(a[:,:,5]==4)
        t=np.where(release.any(1),release.argmax(1),119)
        diff=(a[:,:,5]!=alt[:,:,5])|(a[:,:,0]!=alt[:,:,0])
        changed=(diff&(np.arange(120)<=t[:,None])).any(1)
        for key,x in dict(c=c,ok=ok,top=top,old=next_basket(old,c),swap=next_basket(swap,c),
                          original=next_basket(a,c),other=next_basket(alt,c^2),changed=changed).items():
            data[arm+'_'+key]=x
    np.savez_compressed(OUT/f'touch-{seed}.npz',**data)
    print(seed,flush=True)
    return data


def report(all_data):
    rows=[]
    for arm in ARMS:
        for group,items in [('first',all_data[:8]),('repeat',all_data[8:]),('all',all_data)]:
            def fetch(k):
                return np.concatenate([x[arm+'_'+k] for x in items])
            ok=fetch('ok')
            color=fetch('c')[ok]%2
            def hit(k):
                return (fetch(k)[ok]==color).astype(float)
            def away(k):
                return (fetch(k)[ok]==1-color).astype(float)
            rows.append(dict(arm=arm,group=group,n=ok.sum(),repeated=(fetch('top')>=2).mean(),
                same=hit('swap').mean(),site=away('swap').mean(),plain=hit('old').mean(),
                changed=fetch('changed')[ok].mean(),original=hit('original').mean(),
                other=hit('other').mean(),**interval(hit('original')-hit('other'))))
    write('touch',rows)


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        report(list(pool.map(collect,SEEDS)))
