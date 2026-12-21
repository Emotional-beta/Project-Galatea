"""Execute the chosen 600-second visit in a separate copy of the original living body."""
import argparse
from time import perf_counter
from f_life import (np,ROOT,OUT,CFG,E,specific,verify,save,restore,readnp,token,
                    batches,Household,run_jobs,indices,check_snapshot,snapshot,digest,csvout)
from daylife import Days
from e_assay import effect
from cluster import output
from routes import choose

VISIT = 28
LOCK = OUT/'F-time.sha256'


class Visit(Days):
    """Called only after normal supply and the autonomous sleep/food decision."""
    def provision(self):
        return False

    def decide(self,draw):
        return np.full(len(self.ids),-1,int),np.zeros(len(self.ids),int)

    def play(self,mask,draw):
        assert mask.all()
        # The entire slot is an excursion returning to its starting position.
        self.at_table += 600
        return np.full(len(self.ids),VISIT,int)


def visit(p,idx):
    body = Days.select(p,idx)
    body.__class__ = Visit
    # No hook should send this copy's activity back to the household trace.
    if hasattr(body,'observer'):
        del body.observer
    body.at_table = np.zeros(len(idx),int)
    begin = body.y.at.copy()
    origin = body.y.pos.copy()
    trace = body.step()
    np.testing.assert_array_equal(body.y.pos,origin)
    np.testing.assert_array_equal(body.y.at,begin+600)
    np.testing.assert_array_equal(body.at_table,600)
    np.testing.assert_array_equal(trace[:,5],VISIT)
    return body,trace


class Clock(Household):
    def __init__(self,p,steps,state,prior,when):
        super().__init__(p,steps,state,prior=prior)
        self.when = when
        self.end = np.full((len(when),16),np.nan,'f4')
        self.start_body = np.full((len(when),8),np.nan)
        self.times = np.zeros((len(when),2),np.int64)
        self.hit_count = np.zeros(len(when),int)
        self.paid = None

    def note_body(self,p,act):
        r = np.flatnonzero(self.when==p.tick)
        if not len(r):
            return
        np.testing.assert_array_equal(act[r],-1)
        self.start_body[r] = np.column_stack([p.y.pos[r],p.y.obj[r],p.y.bin[r],
                                               p.y.energy[r],p.s[r]*100,p.y.at[r]])
        body,trace = visit(p,r)
        self.paid = (r,body)
        self.end[r] = trace
        self.times[r,0] = p.y.at[r]
        self.times[r,1] = body.y.at
        self.hit_count[r] += 1

    def record(self,p,z,note):
        if self.paid is not None:
            r,paid = self.paid
            assert p.tick==paid.tick
            for field in ('energy','at','diet'):
                np.testing.assert_array_equal(getattr(p.y,field)[r],getattr(paid.y,field))
            for field in ('s','asleep','calories','pending','expected','interval','brain','belief',
                          'totalgain','spent','alive'):
                np.testing.assert_allclose(getattr(p,field)[r],getattr(paid,field),rtol=1e-6,atol=1e-7)
            self.paid = None
        super().record(p,z,note)


def delays(chosen,when,original,now,visit_end):
    tick = when[:,None,None]
    active = (original!=10)&(original!=27)
    walking = (original<4) | ((original>=21)&(original<=25))
    result = np.where(chosen[...,None],visit_end[:,None,None,:],now[:,None,None,:])
    departure = tick+chosen
    lost = chosen & active[:,None,None]
    delta = effect(chosen.astype(float))
    flipped = np.any(chosen[:,0]!=chosen[:,1],1)
    facts = dict(departure=departure,spent_seconds=600*(departure-tick),
                 displaced=lost,end=result,code=np.where(chosen,VISIT,original[:,None,None]))
    scores = dict(flip=flipped,flipped_active=flipped&active,flipped_walk=flipped&walking,
                  flipped_task=flipped&active&~walking,flipped_idle=flipped&~active,
                  move=walking,active=active,spent_difference=10*delta,
                  active_difference=effect(lost.astype(float)),reversed=delta<0,
                  avg_minutes=10*chosen.mean((1,2)))
    return facts,scores


def run(job):
    check_snapshot(LOCK)
    seed,arm = job
    name = token(seed,arm)
    timer = perf_counter()
    with np.load(OUT/'assay'/name) as z:
        ids,group,when,choice = (z[k] for k in ('ids','group','body_free_tick','stay_picked'))
        np.testing.assert_array_equal(choice,choose(z['stay_p'],z['desk_left'][:,None,None],
                                                   z['u'][:,-1,None,None]))
    p,_,state,_,_,prior = restore(seed,arm,E)
    indices(seed,p.ids,ids)
    clock = Clock(p,int(when.max()-p.tick+1),state,prior,when).advance(p)
    verify(p,clock)
    np.testing.assert_array_equal(clock.hit_count,1)
    assert np.isfinite(clock.start_body).all() and np.isfinite(clock.end).all()
    i = np.arange(len(ids))
    j = when-clock.begin
    assert clock.free[i,j].all()
    with np.load(OUT/'raw'/'main'/name) as raw:
        np.testing.assert_array_equal(raw['ids'],ids)
        original = raw['specific'][:,:clock.free.shape[1]]
        np.testing.assert_array_equal(original,specific(clock))
        np.testing.assert_array_equal(raw['pos'][:,:clock.free.shape[1]],clock.before_position)
    with np.load(OUT/'raw'/'old'/name) as raw:
        np.testing.assert_array_equal(raw['trace'][:,:clock.free.shape[1]],clock.trace)
    alternative = original[i,j]
    after = clock.trace[i,j]
    np.testing.assert_array_equal(clock.end[:,6:],after[:,6:])
    np.testing.assert_array_equal(clock.end[:,:5],clock.start_body[:,:5])
    data,score = delays(choice,when,alternative,after,clock.end)
    save(OUT/'time'/name,ids=ids,group=group,tick=when,clock=clock.times,before=clock.start_body,
         original=alternative,leave=after,visit=clock.end,choice=choice,**data)
    print(name,int(score['flip'].sum()),int(score['flipped_active'].sum()),
          round(perf_counter()-timer,1),flush=True)
    return job,(ids,group,score),dict(arm=arm,seed=seed,slots=len(ids),
                                      receipt=digest(OUT/'time'/name))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','initial','confirm','all'])
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/n for n in ('TIME.md','f_time.py','f_life.py','f_assay.py','config.json')])
    check_snapshot(LOCK)
    if args.stage=='plan':
        return
    if args.stage!='all':
        records = run_jobs(run,batches(args.stage),args.workers)
        csvout(OUT/f'time-{args.stage}.csv',(x[2] for x in records))
        reports = {k:data for k,data,row in records}
    else:
        reports = {}
        for job in batches('all'):
            z = readnp(OUT/'time'/token(*job))
            facts,score = delays(*(z[k] for k in ('choice','tick','original','leave','visit')))
            for key,x in facts.items():
                np.testing.assert_array_equal(x,z[key])
            reports[job] = z['ids'],z['group'],score
    if args.stage!='confirm':
        output(reports,args.stage,OUT,'f-time',CFG)

if __name__=='__main__':
    main()
