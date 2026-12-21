"""003-F living household. Record prior states for the separately evaluated fork choices."""
import argparse
from time import perf_counter
from workshop import Workshop, sample, CFG, ROOT, np
from e_life import (OUT as E, restore, DAY, batches, EXAMPLE, ARMS, GROUPS, token, readnp,
                    verify, specific, observations, gestures, save_main, indices, save, snapshot,
                    check_snapshot, digest, run_jobs, csvout)
from daylife import compare_future

STEPS = CFG['days']*DAY
OUT = ROOT/'results'
LOCK = OUT/'F-plan.sha256'


class Household(Workshop):
    def __init__(self,p,steps,*args,**kwargs):
        super().__init__(p,steps,*args,**kwargs)
        assert p.mode=='steady' and p.retuned and p.burn==.5 and p.sleep_tau==3.5
        n = len(p.ids)
        shape = n,(steps+DAY-1)//DAY
        data = dict(tick=np.full(shape,-1,'i4'))
        for key in ('food','available','holding','asleep','actual','energy','sleep','value',
                    'nap','stop','diet','at','pressure'):
            data[key] = np.full(shape,np.nan)
        for key in ('calories','pending','expected','interval','belief'):
            data[key] = np.full((*shape,2),np.nan)
        self.starts = data

    def note_body(self,p,act):
        # Feed on the first freely initiated meal of a calendar day. Never read its outcome.
        q = (p.tick-self.begin)//DAY
        b = self.starts
        i = np.flatnonzero(((act==11)|(act==12)) & (b['tick'][:,q]<0))
        if not len(i):
            return
        k = act[i]-11
        b['tick'][i,q] = p.tick
        b['food'][i,q] = k
        b['available'][i,q] = p.stock[i,k]
        b['holding'][i,q] = (p.y.obj[i]<0).any(1)
        b['stop'][i,q] = p.stop_cost*b['holding'][i,q]
        b['energy'][i,q] = p.y.energy[i]
        b['pressure'][i,q] = p.s[i]
        b['asleep'][i,q] = p.asleep[i]
        b['sleep'][i,q] = p.sleep_onset[i]
        b['at'][i,q] = p.y.at[i]
        b['diet'][i,q] = p.y.diet[i]
        for key in ('calories','pending','expected','interval','belief'):
            b[key][i,q] = getattr(p,key)[i]
        nap,value = compare_future(p.tick-12,p.asleep[i],p.s[i],p.y.energy[i]+p.expected[i].sum(1),
                                   p.belief[i],False,p.retuned)
        b['value'][i,q] = value[np.arange(len(i)),k]
        b['nap'][i,q] = nap
        # The private nutrient code is kept solely for downstream physical settlement.
        b['actual'][i,q] = np.where(k==p.fertile()[i],28.,4.)

    def validate_bites(self):
        x = self.starts
        i,d = np.where(x['tick']>=0)
        j = x['tick'][i,d] - self.begin
        np.testing.assert_array_equal(self.trace[i,j,5],x['food'][i,d]+11)
        later = j+2 < self.trace.shape[1]
        np.testing.assert_array_equal(self.trace[i[later],j[later]+2,12],x['actual'][i[later],d[later]])
        assert (x['available'][i,d]>0).all()


def run(job):
    check_snapshot(LOCK)
    seed,arm = job
    timer = perf_counter()
    name = token(seed,arm)
    p,m,state,network,lamp,prior = restore(seed,arm,E)
    past = readnp(E/'gesture'/name)
    indices(seed,p.ids,past['ids'])
    assert p.tick==past['tick']==CFG['start']*DAY
    t = Household(p,STEPS,state,prior=prior).advance(p)
    verify(p,t)
    t.validate_bites()
    extra = specific(t)
    notes = observations(seed,t)
    log = gestures(t,notes,OUT,name,past)
    z = save_main(p,m,state,network,lamp,t,OUT,name,t.signals(),extra,prior)
    forks = t.fork_log()
    i,j = forks['i'],forks['j']
    np.testing.assert_array_equal(sample(forks['p'],forks['u']),t.intent[i,j])
    assert (t.intent==t.device).all()
    save(OUT/'forks'/name,ids=p.ids,**forks)
    save(OUT/'bites'/name,ids=p.ids,**t.starts)
    save(OUT/'events'/'main'/name,**notes,**log)
    save(OUT/'raw'/'main'/name,**z,**t.room_data(),final_pos=p.y.pos,alive=p.alive,
         specific=extra,high=p.first)
    elapsed = round(perf_counter()-timer,2)
    print(name,len(p.ids),len(i),int(t.stowed[i,j].sum()),elapsed,flush=True)
    return dict(seed=seed,arm=arm,persons=len(p.ids),survived=p.alive.sum(),
                lowest=t.trace[...,6].min(),entries=t.enter.sum(),turns=t.won.sum(),
                stored=t.stowed.sum(),forks=len(i),after=t.stowed[i,j].sum(),
                days_with_meal=(t.starts['tick']>=0).sum(),seconds=elapsed,
                hash=digest(OUT/'raw'/'main'/name),bites=digest(OUT/'bites'/name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers',type=int,default=CFG['workers'])
    args = parser.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/n for n in ('PROTOCOL.md','LIMIT.md','f_life.py','workshop.py','config.json')])
    check_snapshot(LOCK)
    if args.stage!='plan':
        rows = run_jobs(run,batches(args.stage,True),args.workers)
        csvout(OUT/f'life-{args.stage}.csv',rows)

if __name__=='__main__':
    main()
