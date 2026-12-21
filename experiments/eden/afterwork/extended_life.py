"""Paired active visits after the long E schedule. Each world uses its own prior movements."""
import argparse
from time import perf_counter
from f_life import (np,ROOT,OUT,CFG,E,DAY,STEPS,readnp,save,indices,restore,token,
                    observations,gestures,verify,specific,snapshot,check_snapshot,digest,
                    csvout,run_jobs,batches)
from e_life import EA
from d_life import continue_lamp
from c_life import action,continue_motion,f,update
from room import BASE
from visiting_shop import VisitingShop
from visits import roster
from long_inputs import guard

ORIGIN = E/'long'/'checkpoints'/'6'
LONG = OUT/'extended'
LOCK = OUT/'F-extension.sha256'
MODES = ('texture','pooled')
SPAN = 3
assert STEPS==DAY*56
STATE = ('body','minds','eyes','network','lamps','room','gesture')
OUTPUTS = (*STATE,'events','physical','fork')
SPARSE = ('i','tick','condition','switched','stowed','cue','visit','u','action','next_inside',
          'p','base','absent','swapped','raw_counts')


def fork(t,seed,previous):
    n = len(t.ids)
    home,guest,group = roster(seed,t.ids,t.table_side)
    v = t.fork_log()
    i,j = v['i'],v.pop('j')
    assert (t.slot[i,j]==1).all() and t.seen[i,j].all()
    assert t.near[t.partner[i,j],j].all()
    visits = previous[:,None]+t.enter.cumsum(1)
    observed = dict(ids=t.ids,group=group,marks=t.marks,home=home,guest=guest,
                    table_side=t.table_side,**v,tick=j+t.begin,condition=t.condition[i,j],
                    switched=t.switched[i,j],stowed=t.stowed[i,j],cue=t.cue[i,j],
                    visit=visits[i,j],action=t.intent[i,j],next_inside=t.trace[i,j,0]>=BASE,
                    final_visits=visits[:,-1])
    np.testing.assert_array_equal(observed['next_inside'],observed['action']!=2)
    np.testing.assert_array_equal(t.shape[i,j],t.marks[np.where(t.condition[i,j],guest[i],home[i])])
    assert ((v['p'][:,:-1].cumsum(1)<v['u'][:,None]).sum(1)==t.intent[i,j]).all()
    np.testing.assert_allclose(v['swapped'].sum(1),np.ones(len(i)),atol=1e-12)
    return observed


def segment(source,folder,name,seed,arm,channel,part):
    p,minds,eyes,network,lamp,room = restore(seed,arm,source)
    assert p.tick==800*DAY+part*STEPS
    past = readnp(source/'gesture'/name)
    indices(seed,p.ids,past['ids'])
    assert past['tick']==p.tick
    previous = np.zeros(len(p.ids),int) if not part else readnp(source/'fork'/name)['final_visits']
    t = VisitingShop(p,STEPS,eyes,channel,prior=room).advance(p)
    verify(p,t)
    assert p.alive.all() and (t.intent==t.device).all()
    extra = specific(t)
    data = fork(t,seed,previous)
    if channel=='pooled':
        np.testing.assert_array_equal(data['p'],data['swapped'])
    notes = observations(seed,t)
    gestures(t,notes,folder,name,past)
    save(folder/'events'/name,**notes)
    train,_ = f.advance(p,minds,t)
    f.save(p,train,folder,name)
    personal,_ = update(t.begin,t.view,extra,eyes)
    save(folder/'eyes'/name,ids=p.ids,mate=t.mate,side=t.side,marks=t.marks,
         h=t.h,body_hash=digest(folder/'body'/name),**personal)
    save(folder/'network'/name,**continue_motion.advance(network,t.view,action(t.trace,t.note),t.begin))
    save(folder/'lamps'/name,**continue_lamp(lamp,t.signals(),t.begin))
    save(folder/'room'/name,**t.state(p.ids,t.begin,extra,room))
    save(folder/'physical'/name,ids=p.ids,begin=t.begin,pos=t.before_position,action=extra,
         partner=t.partner[:,::DAY],enter=t.enter,remaining=t.remaining,stowed=t.stowed,
         pattern=t.picture,seen=t.seen,shape=t.shape,intent=t.intent,won=t.won,
         energy=t.trace[...,6],final=p.y.pos,alive=p.alive)
    data.update(alive=p.alive,min_energy=t.trace[...,6].min(1))
    save(folder/'fork'/name,**data)
    return data


def run(job):
    seed,arm,channel = job
    name = token(seed,arm)
    check_snapshot(LOCK)
    start = perf_counter()
    source = ORIGIN
    receipts = [digest(LOCK),digest(E/'long'/'LONG-plan.sha256')]
    pieces = []
    resumed = 0
    for part in range(SPAN):
        folder = LONG/channel/str(part+1)
        start_files = STATE if not part else STATE+('fork',)
        stamp = np.array([*receipts,*(digest(source/k/name) for k in start_files)])
        path = folder/'receipt'/name
        if path.exists():
            r = readnp(path)
            np.testing.assert_array_equal(r['stamp'],stamp)
            for key in OUTPUTS:
                assert r[key].item()==digest(folder/key/name),key
            data = readnp(folder/'fork'/name)
            resumed += 1
        else:
            data = segment(source,folder,name,seed,arm,channel,part)
            save(path,stamp=stamp,**{key:digest(folder/key/name) for key in OUTPUTS})
        pieces.append(data)
        receipts.append(digest(path))
        source = folder
        print(channel,name,part+1,len(data['i']),round(perf_counter()-start,1),flush=True)
    merged = {k:np.concatenate([p[k] for p in pieces]) for k in SPARSE}
    for k in ('ids','group','marks','home','guest','table_side','alive'):
        for p in pieces[1:]:
            np.testing.assert_array_equal(p[k],pieces[0][k])
        merged[k] = pieces[0][k]
    assert (np.diff(merged['tick'])>=0).all()
    target = LONG/'events'/channel/name
    save(target,**merged)
    return dict(seed=seed,arm=arm,channel=channel,persons=len(data['ids']),
                survived=merged['alive'].sum(),minimum=min(p['min_energy'].min() for p in pieces),
                opportunities=len(merged['i']),stowed=(merged['stowed']&~merged['switched']).sum(),
                resumed=resumed,seconds=round(perf_counter()-start,1),digest=digest(target))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/k for k in ('extended_life.py','visiting_shop.py','config.json',
                      'EXTENDED.md','workshop.py','f_life.py')]+
                      [EA/k for k in ('long_inputs.py','cluster.py','visits.py','long_life.py')])
    check_snapshot(LOCK)
    if args.stage!='plan':
        selected = batches(args.stage)
        guard(selected)
        jobs = [(s,a,c) for s,a in selected for c in MODES]
        rows = run_jobs(run,jobs,args.workers)
        guard(selected)
        csvout(OUT/f'extension-{args.stage}.csv',rows)


if __name__=='__main__':
    main()
