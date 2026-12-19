"""Supplement: learn visible, local transitions and replay the last six days.
Nothing in the observer receives stage-transition rules or removal labels.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from world import OUT, RAW, SEEDS, CFG, LOOK, key, DAY, BLOCK, habitat

TEST=26817
FOLDER=OUT/'chain'
TICKS=CFG['days']*DAY
OFFSET=(CFG['day_zero']-86)*DAY
SKY=np.array([habitat.weather_at(OFFSET+t) for t in range(TICKS)])
# Each sensor row: local site, state before contact, state after contact,
# motor channel, local precipitation (2 = unknown), sensed wheel response.
# Appearance codes are indexed categorically; changes are never supplied
# for times when a sleeping or distant observer could not see the bed.
def sensors(seed,arm):
    source=RAW if seed!=TEST else OUT/'holdout/life'
    parts=[]
    for b in range(1,5):
        with np.load(source/f'part{b}-{key(seed,arm)}') as f:
            ids=f['ids']
            z=f['trace']
            note=f['note']
            states=f['state']
            prev=np.column_stack((f['start'],z[:,:-1,0].astype(int)))
            near=LOOK[prev]
            awake=z[:,:,5]!=13
            site=np.where(awake,near,-1)
            obs=np.full((len(ids),BLOCK,6),-1,'i1')
            obs[:,:,0]=site
            sky=SKY[(b-1)*BLOCK:b*BLOCK]
            obs[:,:,4]=np.where(awake,sky==1,2)
            obs[:,:,3]=note[:,:,3]
            obs[:,:,5]=np.where(note[:,:,3]==1,note[:,:,4],-1)
            touch=obs[:,:,3]>=0
            np.testing.assert_array_equal(site[touch],note[:,:,0][touch])
            rows,cols=np.where(site>=0)
            j=site[rows,cols]
            # The lab reconstructs the actual pre-contact view. Phase changes
            # and rain are applied by the world, never by the learner.
            post=states[rows,cols,j,0]
            pre=post.copy()
            where=np.flatnonzero(touch[rows,cols])
            rr,tt=rows[where],cols[where]
            before=states[rr,tt-1].astype('i2')
            before[tt==0]=f['initial_state'][rr[tt==0]]
            for slot in np.unique(tt[tt%12==0]):
                ix=tt==slot
                snapshot=before[ix]
                habitat.advance(snapshot,(b-1)*BLOCK+slot+OFFSET,sky[slot])
                before[ix]=snapshot
            pre[where]=before[np.arange(len(rr)),j[where],0]
            obs[rows,cols,1]=pre%10+6*(pre//10)
            obs[rows,cols,2]=post%10+6*(post//10)
            parts.append(obs)
    return ids,np.concatenate(parts,axis=1)


@njit(cache=True)
def motor(row):
    # The wheel has a visible moving / still response. Its motion and water
    # supply are retained in the lab's removal of irrigation alone.
    if row[3]==1 and row[5]==0:
        return 4
    return row[3]


@njit(cache=True)
def pulse(t,rain):
    return (8 if t%72==0 else 5)+rain


@njit(cache=True)
def attend(obs,start,stop,table):
    # Learn both precipitation-specific and marginal pulse transitions.
    for t in range(start,stop):
        j,pre,post,action,rain,_=obs[t]
        if j<0:
            continue
        if t>0 and t%12==0 and obs[t-1,0]==j:
            old=obs[t-1,2]
            table[pulse(t,rain),old,pre]+=1
            table[pulse(t,2),old,pre]+=1
        if action>=0:
            table[motor(obs[t]),pre,post]+=1


@njit(cache=True)
def advance(dist,m,event):
    answer=np.zeros(12)
    for u in range(12):
        if dist[u]==0:
            continue
        src=m[event,u]
        count=src.sum()
        if count==0 and event>=5:
            src=m[7 if event<8 else 10,u]
            count=src.sum()
        if count==0:
            answer[u]+=dist[u]
        else:
            for v in range(12):
                if src[v]:
                    answer[v]+=dist[u]*src[v]/count
    return answer


@njit(cache=True)
def simulate(obs,table,site,t0,end,use_rain):
    # Anchor both continuations to the same *old* observation. No later
    # flower colours (including the query frame) enter either trajectory.
    action=obs[t0,3]
    dist=np.zeros(12)
    dist[obs[t0,1]]=1
    omitted=dist.copy()
    for t in range(t0,end+1):
        if t>t0 and t%12==0:
            event=pulse(t,obs[t,4] if use_rain else 2)
            dist=advance(dist,table,event)
            omitted=advance(omitted,table,event)
        if t==end or obs[t,0]!=site or obs[t,3]<0:
            continue
        k=motor(obs[t])
        dist=advance(dist,table,k)
        if t//DAY!=t0//DAY or obs[t,3]!=action:
            omitted=advance(omitted,table,k)
    return dist[4]+dist[10],omitted[4]+omitted[10]


@njit(cache=True)
def one_life(obs):
    days=len(obs)//DAY
    # indices are day, garden, queried tick, then information on up to 24
    # day/action groups. Each sighting uses a model frozen the previous night.
    where=np.zeros((days*4,3),np.int32)
    data=np.zeros((days*4,24,7))
    table=np.zeros((11,12,12),np.int32)
    count=0
    for d in range(days):
        visited=np.zeros(4,np.bool_)
        start=d*DAY
        for t in range(start,start+DAY):
            site=obs[t,0]
            if site<0 or visited[site]:
                continue
            visited[site]=True
            if d<6 or obs[t,1]%6!=4:
                continue
            where[count,0]=d
            where[count,1]=site
            where[count,2]=t
            for q in range(start-6*DAY,start):
                k=obs[q,3]
                if obs[q,0]!=site or k<0:
                    continue
                idx=4*(d-q//DAY-1)+k
                facts=data[count,idx]
                if facts[0]==0:
                    facts[0]=q+1
                    facts[3],facts[4]=simulate(obs,table,site,q,t,True)
                    facts[5],facts[6]=simulate(obs,table,site,q,t,False)
                facts[1]=q+1
                if obs[q,1]!=obs[q,2]:
                    facts[2]=q+1
            count+=1
        attend(obs,start,start+DAY,table)
    return where[:count].copy(),data[:count].copy(),table


def calculate(job):
    s,a=job
    ids,obs=sensors(s,a)
    records=[];indices=[];stored=[]
    for r in range(len(ids)):
        ix,info,model=one_life(obs[r])
        indices.append(np.column_stack((np.full(len(ix),r),ix)))
        records.append(info)
        stored.append(model)
    idx=np.concatenate(indices)
    np.savez_compressed(FOLDER/key(s,a),ids=ids,idx=idx,records=np.concatenate(records),
                        counts=np.stack(stored),recent=obs[:,-6*DAY:])
    print(s,a,len(idx),flush=True)


if __name__=='__main__':
    FOLDER.mkdir(parents=True,exist_ok=True)
    one_life(np.full((DAY,6),-1,'i1'))
    seeds=list(map(int,sys.argv[1:])) or SEEDS+[TEST]
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(calculate,[(s,a) for s in seeds for a in CFG['arms']]))
