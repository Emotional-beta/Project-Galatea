"""002-D. Recorded incidents, personal values and action proposals before any intervention."""
from pathlib import Path
import json
from natural import (HERE, BOARD as G, OUT as NAT, Garden, DAY, np, distance, write_csv)

CFG=json.loads((HERE/'config.json').read_text())
OUT=NAT.parent
RAW=OUT/'flower'
GROUPS={'old':CFG['old'], **{str(s):[s] for s in CFG['previous']+[CFG['fresh'],CFG['example']]}}
SEEDS=sum(GROUPS.values(),[])
MODES=('open','solved','noise','shuffled','reversed','flat','bonus')
TIMES=('free','later')
W=CFG['window']
BASE=72*DAY


def source(seed):
    return OUT/'birth' if seed==CFG['fresh'] else HERE.parent/'horizon/results/natural'


def random(seed,i,stream):
    return np.random.default_rng([CFG['rng'],seed,int(i),stream])


def transfer(seed,ids,key):
    """Replay personal movement and digestion from days 66–72, before the flower."""
    with np.load(source(seed)/f'wide-{key}') as f:
        z,start=f['trace'],f['start']
        np.testing.assert_array_equal(ids,f['ids'])
    result=[]
    for i,origin,x in zip(ids,start,z):
        a=x[:,5].astype(int)
        before=np.r_[origin,x[:-1,0].astype(int)]
        span=CFG['horizon']
        t=np.flatnonzero((a<4)&(np.arange(len(x))+span<=len(x)))
        token=4*before[t]+a[t]
        first=np.zeros(len(t),bool)
        first[np.unique(token,return_index=True)[1]]=True
        # At t=0 recover the deficit immediately before the action from energy balance.
        e=x[:,6].astype(float)
        prev=np.r_[e[0]+.5-x[0,12],e[:-1]]
        gain=np.maximum(0,np.maximum(64-prev,0)-np.maximum(64-e,0))/28
        relief=np.convolve(gain,np.ones(span),'valid')[t]
        def gap(r):
            k=CFG['prior']
            def avg(mask):
                return (r[mask].sum()+k*r.mean())/(mask.sum()+k)
            return avg(first)-avg(~first)
        assert len(t) and first.any() and (~first).any()
        result.append([first.sum(),(~first).sum(),gap(relief),gap(random(seed,i,1).permutation(relief))])
    return np.array(result)


def observe(p,side,opened):
    """Posterior over which single lever opens the flower. 2 means press both."""
    compatible=(np.arange(2)==side)|(side==2)
    posterior=p*(compatible==opened)
    return posterior/posterior.sum()


def entropy(p):
    return -sum(v*np.log2(v) for v in p if v)


def information(belief,side,volatile=False):
    # Expected information about the *next* controlling lever.
    prior=np.full(2,.5) if volatile else belief
    chance=belief[side] if side!=2 else 1.
    residual=0.
    for out,weight in [(True,chance),(False,1-chance)]:
        if weight:
            q=prior if volatile else observe(belief,side,out)
            residual+=weight*entropy(q)
    return entropy(prior)-residual


def apparatus(seed,ids):
    # Physical controller, demonstration side, offered single side, key order,
    # fresh controller on a noisy test, fresh controller on its verification.
    env=np.stack([random(seed,i,2).integers(2,size=6) for i in ids])
    evidence=[]
    for truth,demo,side,*_ in env:
        p=observe(np.full(2,.5),2,True)
        un=observe(p,2,True)
        solved=observe(p,demo,demo==truth)
        evidence.append([information(un,side),information(solved,side),
                         information(un,side,True),information(un,2)])
    data=np.array(evidence)
    assert (data==[1,0,0,0]).all()
    return env,data


def propose(seed,f,past,env,info,alternative=None):
    # Stops at the first accepted intention. Later unmodified actions are
    # never used to decide what to do once a path has diverged.
    z=f['trace']
    n=len(z)
    shape=(n,len(TIMES),len(MODES))
    take=np.full(shape,-1,int)
    command=take.copy()
    first=np.full(shape[:2],-1,int)
    chances=np.zeros(shape[:2],int)
    pay=past[:,2]
    value=np.column_stack([pay*info[:,0],pay*info[:,1],pay*info[:,2],
                           past[:,3]*info[:,0],-pay*info[:,0],0*pay,CFG['bonus']*info[:,0]])
    if alternative is not None:
        value.fill(0)
        value[:,[0,3,4]]=alternative*info[:,0,None]
    for i,ident in enumerate(f['ids']):
        t0,w,site=(int(f[k][i]) for k in ('t0','wake','site'))
        if t0<0 or w<0:
            continue
        stop=min(w+W,len(z[i]))
        t=np.arange(t0+1,stop)
        prev=z[i,t-1,0].astype(int)
        dist=distance(prev,site)
        free=(z[i,t,5]<=10)&(z[i,t-1,1:3]>=0).all(1)
        recall=random(seed,ident,3).random(len(z[i]))[t]<CFG['memory_rate']
        # The path must have left; a chance revisit closes the episode.
        far=dist>=CFG['minimum_distance']
        seen_again=np.maximum.accumulate(np.maximum.accumulate(far)&(dist==0))
        available=free & far & recall & ~seen_again
        order=env[i,3]
        draws=random(seed,ident,4).gumbel(size=(len(z[i]),3))[t]*CFG['temperature']
        cost=CFG['price']*(dist+2)
        single=draws[:,order,None]+value[i]-cost[:,None]
        repeat=draws[:,1-order,None]-cost[:,None]
        prefer=single>repeat
        willing=np.maximum(single,repeat)>draws[:,2,None]
        for h in range(2):
            use=available & ((t>=w) if h else True)
            if not use.any():
                continue
            first[i,h]=t[use][0]
            chances[i,h]=use.sum()
            accept=use[:,None]&willing
            a=np.flatnonzero(accept.any(0))
            x=accept[:,a].argmax(0)
            take[i,h,a]=t[x]
            command[i,h,a]=np.where(prefer[x,a],env[i,2],2)
    for j in (2,5):
        np.testing.assert_array_equal(take[:,:,1],take[:,:,j])
        np.testing.assert_array_equal(command[:,:,1],command[:,:,j])
    return dict(take=take,command=command,first=first,available_slots=chances,values=value)
