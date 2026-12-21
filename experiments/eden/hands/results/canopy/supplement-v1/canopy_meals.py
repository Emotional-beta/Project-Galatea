"""Follow each test opportunity to the first actual meal, without changing any decision."""
from canopy_base import (np,eq,BEGIN,DAY,CYCLE,SPAN,JOBS,OUT,SITES,roster,
                         token,folder,readnp,save,csvout)
from canopy_score import choice_file,utility


def uptake(d,trace,basket,start):
    who = d["id"]
    j = d["tick"]-start
    n = trace.shape[1]
    assert ((j>=0)&(j<n)).all()
    eq(trace[who,j,0],d["endpos"])
    # First actual meal, including one on the decision step. Do not condition
    # on the new layout remaining in force or attribute an overlapping meal twice as gain.
    acts = trace[...,5].astype(int)
    after = np.where(np.isin(acts,[11,12]),np.arange(n),n)
    first = np.minimum.accumulate(after[:,::-1],axis=1)[:,::-1][who,j]
    valid = (first<n)&(first-j<DAY)
    slot = np.minimum(first,n-1)
    kind = np.where(valid,acts[who,slot]-11,-1)
    due = np.where(valid,np.where(kind==d["fertile"],28,4),0)
    cleared = valid&(first+2<n)
    eq(trace[who[cleared],first[cleared]+2,12],due[cleared])
    took = valid&basket[who,slot]
    target = (d["opts"][:,0]==0)|(d["opts"][:,0]==1)
    eq(trace[who[target],j[target],0],SITES[d["opts"][target,0]])
    current = valid&(first//CYCLE==j//CYCLE)
    ate_here = current&~took&target&(trace[who,slot,0]==d["endpos"])
    eq(kind[ate_here],d["truth"][ate_here]^d["opts"][ate_here,0])
    oral = utility(d["opts"],d["truth"],d["fertile"])
    return dict(meal_tick=np.where(valid,first+start,-1),minutes=np.where(valid,(first-j)*10,-1),
                meal_kind=kind,replenishment=due,digested=cleared,basket=took,original=current,
                ate_here=ate_here,immediate=ate_here&(first==j+1),departed=target,
                step_gain=oral[:,0]-oral[:,1],changed=d["opts"][:,0]!=d["opts"][:,1])


def journeys(job):
    name=token(*job)
    events = readnp(choice_file("linked",job))
    data = {k:v[events["block"]>=2] for k,v in events.items()}
    t,food = [],[]
    for block in (2,3):
        with np.load(folder("linked",block)/"raw"/name) as raw:
            assert raw["begin"]==BEGIN+SPAN*block
            t.append(raw["trace"])
            food.append(raw["eat"])
    trace = np.concatenate(t,axis=1)
    data.update(uptake(data,trace,np.concatenate(food,axis=1),BEGIN+SPAN*2))
    path = OUT/"journeys"/name
    save(path,**data)
    return path,data


def meals():
    records,paths = [],[]
    for job in JOBS:
        path,d = journeys(job)
        paths.append(path)
        for i in range(len(d["id"])):
            records.append((job[0],int(d["id"][i]),int(d["step_gain"][i]),bool(d["changed"][i]),
                            bool(d["departed"][i]),int(d["minutes"][i]),int(d["replenishment"][i]),
                            bool(d["basket"][i]),bool(d["ate_here"][i]),bool(d["immediate"][i]),
                            int(d["landing"][i]>=0),int(d["opposite"][i])))
    seed,who,gain,changed,walk,minutes,dose,basket,here,now,arr,opp=np.array(records).T
    rows = []
    for group,in_group in (("initial",seed==46501),("replication",seed!=46501),("pooled",seed>0)):
        for key,subset in (("all",seed>0),("changed",changed>0),("favorable",gain>0),
                           ("adverse",gain<0),("same_score",gain==0),("arrival",arr>0),
                           ("opposite_arrival",(arr>0)&(opp>0)),("absent",arr==0)):
            mask = in_group&subset
            seen = mask&(minutes>=0)
            rows.append(dict(group=group,subset=key,n=int(mask.sum()),changed=int(changed[mask].sum()),
                             departed=int(walk[mask].sum()),ate_here=int(here[mask].sum()),
                             next_tick=int(now[mask].sum()),ate_here28=int((mask&(here>0)&(dose==28)).sum()),
                             ate_here4=int((mask&(here>0)&(dose==4)).sum()),
                             next28=int((mask&(dose==28)).sum()),next4=int((mask&(dose==4)).sum()),
                             next_basket=int(basket[mask].sum()),unobserved=int((mask&~seen).sum()),
                             median_minutes=float(np.median(minutes[seen])) if seen.any() else ""))
    csvout(OUT/"meals.csv",rows)
    return [OUT/"meals.csv",*paths]
