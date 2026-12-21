"""003-E. Carry forward the same household, and separately vary who visits the table."""
import argparse
import json
from time import perf_counter
from visits import ROOT as EA, GuestHall, roster, DAY, Hall, EXAMPLE, np
from d_life import (OUT as D, initial, verify, specific, save_main, TURN, readnp, token,
                    indices, GROUPS, ARMS, run_jobs, snapshot, check_snapshot, save, csvout, digest)
import cues

CFG = json.loads((EA/'config.json').read_text(encoding='utf8'))
OUT = EA/'results'
LOCK = OUT/'E-plan.sha256'
STEPS = DAY*CFG['days']


class Daily(Hall):
    """Keep the pre-decision movement bias for subsequent matched choices."""
    def __init__(self,p,steps,*args,**kwargs):
        super().__init__(p,steps,*args,**kwargs)
        self.bias = np.zeros((len(p.ids),steps),'f4')

    def before(self,p,act):
        self.bias[:,p.tick-self.begin] = p.routine[:,0]
        super().before(p,act)

    def room_data(self):
        return dict(**super().room_data(),bias=self.bias)


def restore(seed,arm,folder=D):
    p,m,state,network,lamp = initial(seed,arm,folder)
    prior = readnp(folder/'room'/token(seed,arm))
    indices(seed,p.ids,prior['ids'])
    assert p.tick == prior['tick']
    return p,m,state,network,lamp,prior


def observations(seed,t):
    n,steps = t.seen.shape
    home = t.mate
    if seed != EXAMPLE:
        h,guest,group = roster(seed,t.ids,t.table_side)
        np.testing.assert_array_equal(h,home)
    else:
        guest,group = home.copy(),t.ids.copy()
    other = getattr(t,'partner',home[:,None])
    changed = getattr(t,'switched',False)
    ask = t.seen & (t.remaining==0) & t.near[other,np.arange(steps)]
    excluded = (ask & changed).sum(1)
    ask &= np.logical_not(changed)
    i,j = np.where(ask)
    k = other[i,j] if hasattr(t,'partner') else home[i]
    assert (k>=0).all()
    np.testing.assert_array_equal(t.shape[i,j],t.marks[k])
    cnt = ask.sum(1)
    col = np.arange(len(i)) - np.repeat(np.cumsum(cnt)-cnt,cnt)
    data = dict(ids=t.ids,marks=t.marks,home=home,guest=guest,group=group,excluded=excluded)
    for key,vals in (('tick',j+t.begin),('mark',t.shape[i,j]),('scene',t.cue[i,j]//3),
                     ('y',t.intent[k,j]==TURN),('condition',k!=home[i])):
        arr = np.full((n,cnt.max()),-1,'i4' if key=='tick' else 'i1')
        arr[i,col] = vals
        data[key] = arr
    return data


def gestures(t,data,folder,name,prior=None):
    supplied = [data[k] for k in ('tick','mark','scene','y')]
    log,state = cues.run(*supplied,initial=prior)
    np.testing.assert_array_equal((data['y']>=0).sum(1),log['learned'])
    save(folder/'gesture'/name,ids=t.ids,tick=t.begin+t.seen.shape[1],**state)
    return log


def run(job):
    seed,arm,mode = job
    check_snapshot(LOCK)
    stamp = perf_counter()
    name = token(seed,arm)
    p,m,state,network,lamp,prior = restore(seed,arm)
    assert p.tick == CFG['start']*DAY
    cls = Daily if mode=='main' else GuestHall
    t = cls(p,STEPS,state,'shared',prior=prior).advance(p)
    verify(p,t)
    extra = specific(t)
    data = observations(seed,t)
    if mode=='main':
        z = save_main(p,m,state,network,lamp,t,OUT,name,t.signals(),extra,prior)
        log = gestures(t,data,OUT,name)
    else:
        z,log = t.compressed(),{}
    save(OUT/'events'/mode/name,**data,**log)
    save(OUT/'raw'/mode/name,**z,**t.room_data(),final_pos=p.y.pos,alive=p.alive,
         specific=extra,high=p.first)
    duration = round(perf_counter()-stamp,2)
    print(mode,name,len(p.ids),int((data['y']>=0).sum()),duration,flush=True)
    return dict(seed=seed,arm=arm,mode=mode,persons=len(p.ids),survived=p.alive.sum(),
                lowest=t.trace[...,6].min(),entries=t.enter.sum(),won=t.won.sum(),
                observed=(data['y']>=0).sum(),reached=(data['y']==1).sum(),
                excluded=data['excluded'].sum(),seconds=duration,archive=digest(OUT/'raw'/mode/name),
                event_hash=digest(OUT/'events'/mode/name))


def batches(stage,example=False):
    seeds = []
    if stage in ('initial','all'):
        seeds.extend(GROUPS['initial']+([EXAMPLE] if example else []))
    if stage in ('confirm','all'):
        seeds.extend(GROUPS['check']+GROUPS['replication'])
    return [(s,a) for s in seeds for a in ARMS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers',type=int,default=CFG['workers'])
    parser.add_argument('--mode',choices=['main','guest'])
    args = parser.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[EA/n for n in ('e_life.py','visits.py','cues.py','PROTOCOL.md','config.json')])
    check_snapshot(LOCK)
    if args.stage=='plan':
        return
    for mode in ([args.mode] if args.mode else ['main','guest']):
        jobs = [(s,a,mode) for s,a in batches(args.stage,mode=='main')]
        rows = run_jobs(run,jobs,args.workers)
        csvout(OUT/f'life-{args.stage}-{mode}.csv',rows)


if __name__=='__main__':
    main()
