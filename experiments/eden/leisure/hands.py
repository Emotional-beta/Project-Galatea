"""Allocate existing hand slots without changing the body, then score actual time."""
from bench import (RAW,OUT,NAT,CFG,SEEDS,PROFILES,T,G,LOC,DAY,np,write_csv)
from concurrent.futures import ProcessPoolExecutor

MODES=['equal','network','attention','unfinished','small','flex']
DIR=OUT/'hands'
METRICS=['minutes','start','finished','consecutive','resume','another_day','uninterrupted',
         'first','lead','trio','minutes_gap','post','complete','finish_first','stop','stay']


def allocate(f,profile):
    # Each step in an allocated slot turns exactly one handle. No outcomes
    # enter Garden. Two assignments of concealed side x two physical wirings.
    full=profile==0
    modes=MODES[:4] if full else [PROFILES[profile]]
    x=f['hand'][profile]
    n=len(x)
    i,time=np.where(x>=0)
    station=x[i,time].astype(int)
    m=len(modes)*4
    concealed=np.tile([0,1,0,1],len(modes))
    outcome=np.tile([0,0,1,1],len(modes))
    counts=np.zeros((n,m,2,2),int)
    record=np.zeros((len(i),m,4),'i1')
    u=f['side'][i,time]
    effects=f['effects'][profile,i,time]
    observed=np.zeros((n,m,2),bool)
    channel=np.arange(m)
    start=np.searchsorted(i,np.arange(n))
    num=np.bincount(i,minlength=n)
    for k in range(int(num.max(initial=0))):
        a=np.flatnonzero(num>k)
        q=start[a]+k
        j=station[q]
        r=a[:,None],channel,j[:,None]
        unresolved=~observed[r]
        left=np.full(unresolved.shape,.5)
        if full:
            # K1 gesture estimate: the joint display always moved three times.
            # Until a single test is observed, the next movement has two possible outcomes.
            v=effects[q]
            known=v[:,outcome[4:8]]
            unknown=np.where(unresolved[:,4:8],v.mean(1)[:,None],known)
            odds=np.exp((unknown-known)*5/.48)
            p=.94*odds/(1+odds)+.03
            left[:,4:8]=np.where(concealed[4:8]==0,p,1-p)
            left[:,8:12]=np.where(unresolved[:,8:12],np.where(concealed[8:12]==0,2/3,1/3),.5)
            pending=counts[r][:,12:16]%CFG['steps']!=0
            left[:,12:16]=(1.+pending[:,:,0])/(2+pending.sum(2))
        hand=(u[q,None]>=left).astype(int)
        if profile==2:
            hand[:]=f['chosen'][a,time[q],None]
        which=(*r,hand)
        counts[which]+=1
        stage=(counts[which]-1)%CFG['steps']+1
        done=stage==CFG['steps']
        observed[r]|=done&(hand==concealed)
        record[q]=np.stack((hand,stage,observed[r],np.where(done,outcome,-1)),axis=-1)
    # Equal and unfinished assignment do not receive the hidden side.
    for off in ([0,12] if full else [0]):
        assert (record[:,off:off+4,0]==record[:,off:off+1,0]).all()
    result=score(f,profile,i,time,station,record,concealed)
    return modes,result.reshape(n,len(modes),4,-1),record.reshape(len(i),len(modes),4,4)


def score(f,profile,i,t,station,record,concealed):
    z=f['trace'][profile]
    n=len(z)
    size=record.shape[1]
    hand,stage,known,opened=record.transpose(2,0,1)
    complete=stage==CFG['steps']
    assert np.array_equal(complete,opened>=0)
    unknown=hand==concealed
    home=LOC[z[:,:,0].astype(int)]
    prev=np.column_stack((LOC[f['start']],home[:,:-1]))
    count=np.bincount(i,minlength=n)
    seq=np.arange(len(i))-np.searchsorted(i,i)
    first=station[np.searchsorted(i,i)]
    focal=station==first
    def sums(v):
        out=np.zeros((n,size),int)
        np.add.at(out,i,v)
        return out
    def anyhit(v):
        return sums(v)>0
    def firstsign(mask):
        pos=np.full((n,size),T,int)
        np.minimum.at(pos,i,np.where(mask,t[:,None],T))
        return sums((pos[i]==t[:,None])*(2*unknown-1))
    def prior_for_cell():
        # Previous interaction with the same physical handle, across interruptions.
        pos=np.full((n,2,2,size),-1,int)
        out=np.full_like(hand,-1,dtype=int)
        k=np.arange(size)
        left=np.searchsorted(i,np.arange(n))
        for l in range(int(count.max(initial=0))):
            a=np.flatnonzero(count>l)
            q=left[a]+l
            idx=(a[:,None],station[q,None],hand[q],k)
            out[q]=pos[idx]
            pos[idx]=q[:,None]
        return out
    prior=prior_for_cell()
    gap=t[:,None]-t[prior]
    again=prior>=0
    # A visit to the other tree or a position outside reach is a departure.
    away=np.cumsum(home!=prev,axis=1)
    left=away[i,t][:,None]>away[i[:,None],t[prior]]
    nextday=t[:,None]//DAY>t[prior]//DAY
    trio=(np.cumsum(np.bincount(i,weights=focal,minlength=n)).astype(int))
    on_focal=focal&(np.cumsum(focal)-trio[i-1]*(i>0)<=3)
    same=again&(gap==1)
    run3=complete&same&(prior>=0)&same[prior,np.arange(size)]
    next_t=np.minimum(T-1,t+1)
    eligible=(t+1<T)&f['opportunity'][profile,i,next_t]
    move=home[i,next_t]!=station
    total=sums(10*np.ones_like(hand))
    return np.stack([total,total>0,anyhit(complete),anyhit(same),anyhit(again&left&(stage>1)),
                     anyhit(again&nextday),anyhit(run3),
                     firstsign((seq==0)[:,None]),firstsign(focal[:,None]&complete),
                     sums(on_focal[:,None]*(2*unknown-1)),sums(10*(2*unknown-1)),
                     anyhit(unknown&again&(stage==1)),sums(complete),
                     anyhit((seq[:,None]==2)&run3),
                     anyhit(eligible[:,None]&move[:,None]&~complete),
                     anyhit(eligible[:,None]&~move[:,None]&~complete)],axis=-1)


def run(pair):
    s,a=pair
    key=f'{a}-{s}.npz'
    with np.load(RAW/key) as f:
        d={k:f[k] for k in f.files}
    arrays=[]
    out={'ids':d['ids'],'metrics':np.array(METRICS),'modes':np.array(MODES)}
    for j,label in enumerate(PROFILES):
        modes,v,rec=allocate(d,j)
        arrays.append(v)
        out[label]=rec
    out['scores']=np.concatenate(arrays,axis=1)
    assert (out['scores'][:,0,:,8].sum(1)==0).all()
    DIR.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DIR/key,**out)
    print(key,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[(s,a) for s in SEEDS for a in CFG['arms']]))
