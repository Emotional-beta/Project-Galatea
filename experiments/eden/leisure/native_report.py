"""Individual engagement, including zeros. Compare working vs blocked physical response."""
from native import DIR
from bench import OUT,CFG,GROUPS,LOC,T,DAY,np,write_csv


def measurements(f,j):
    stage=f['stage'][j]
    table=f['station'][j]
    pos=f['trace'][j,:,:,0].astype(int)
    action=f['trace'][j,:,:,5]
    available=f['offer'][j]
    touch=stage>0
    assert ((action==10)|~touch).all()
    complete=stage==3
    consecutive=(table[:,:-1]==table[:,1:])&touch[:,1:]
    three=complete[:,2:]&consecutive[:,1:]&consecutive[:,:-1]
    n=len(stage)
    resume=np.zeros(n,bool)
    again=np.zeros(n,bool)
    leave=np.zeros(n,bool)
    nextday=np.zeros(n,bool)
    first=np.full(n,-1)
    for i in range(n):
        for s in (0,1):
            t=np.flatnonzero(table[i]==s)
            if len(t):
                if first[i]<0 or t[0]<first[i]:
                    first[i]=t[0]
                nextday[i]|=t[0]//DAY!=t[-1]//DAY
                again[i]|=len(t)>3
                for a,b in zip(t,t[1:]):
                    if stage[i,a]!=3 and np.any(LOC[pos[i,a:b]]!=s):
                        resume[i]=True
                unfinished=t[(stage[i,t]!=3)&(t<T-1)]
                nxt=unfinished+1
                leave[i]|=np.any((available[i,nxt]>0)&(action[i,nxt]<4))
                np.testing.assert_array_equal(stage[i,t],1+np.arange(len(t))%3)
    return dict(minutes=10*touch.sum(1),start=touch.any(1),finished=complete.any(1),
                consecutive=consecutive.any(1),uninterrupted=three.any(1),
                resume=resume,another_day=nextday,post=again,
                walk_after=leave,complete=complete.sum(1),offers=(available>0).sum(1),
                meals=np.isin(action,[11,12]).sum(1),sleep=10*(action==13).sum(1))


def compute(g,seeds):
    parts=[]
    keys=[]
    for s in seeds:
        for a in CFG['arms']:
            with np.load(DIR/f'{a}-{s}.npz') as f:
                d=[measurements(f,j) for j in (0,1)]
                keys.extend((s,int(i)) for i in f['ids'])
                parts.append(np.stack([np.column_stack(list(v.values())) for v in d],axis=1))
    x=np.concatenate(parts).astype(float)
    ids,ix=np.unique(keys,axis=0,return_inverse=True)
    n=len(ids)
    assert len(x)==3*n
    diff=x[:,0]-x[:,1]
    total=np.zeros((n,diff.shape[1]))
    np.add.at(total,ix.ravel(),diff/3)
    weights=np.random.default_rng(CFG['rng']).multinomial(n,np.full(n,1/n),size=CFG['reps'])/n
    low,high=np.percentile(weights@total,[2.5,97.5],axis=0)
    for k,name in enumerate(d[0]):
        yield dict(group=g,metric=name,births=n,paths=len(x),working=x[:,0,k].mean(),
                   blocked=x[:,1,k].mean(),median=np.median(x[:,0,k]),changed=int((diff[:,k]!=0).sum()),
                   delta=diff[:,k].mean(),low=low[k],high=high[k])


if __name__=='__main__':
    write_csv(DIR/'summary.csv',[r for g,seeds in GROUPS.items() for r in compute(g,seeds)])
