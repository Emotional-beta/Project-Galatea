"""Continue F's one lived history. G's other interventions operate only on saved copies."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'afterwork'))
from f_life import (Household, OUT as F, restore, sample, DAY, batches, EXAMPLE, ARMS, GROUPS,
                    token, readnp, verify, specific, observations, gestures, save_main, indices,
                    save, snapshot, check_snapshot, digest, run_jobs, csvout, np)
sys.path.insert(0,str(ROOT))

CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
STEPS = DAY*CFG['days']
OUT = ROOT/'results'
LOCK = OUT/'G-plan.sha256'


def run(job):
    seed,arm = job
    check_snapshot(LOCK)
    timer = perf_counter()
    name = token(seed,arm)
    p,m,state,network,lamp,prior = restore(seed,arm,F)
    previous = readnp(F/'gesture'/name)
    indices(seed,p.ids,previous['ids'])
    assert p.tick==previous['tick']==CFG['start']*DAY
    t = Household(p,STEPS,state,prior=prior).advance(p)
    verify(p,t)
    t.validate_bites()
    assert (p.alive & (p.y.energy>0)).all()
    np.testing.assert_array_equal(t.stowed[:,0],prior['stored'])
    np.testing.assert_array_equal(t.picture[:,0],prior['pattern'])
    np.testing.assert_array_equal(t.remaining[:,0],prior['cool'])
    extra = specific(t)
    notes = observations(seed,t)
    log = gestures(t,notes,OUT,name,previous)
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
    print(name,len(p.ids),int((notes['tick']>=0).sum()),elapsed,flush=True)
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
        snapshot(LOCK,[ROOT/n for n in ('PROTOCOL.md','g_life.py','config.json')]+
                 [ROOT.parent/'afterwork'/n for n in ('workshop.py','f_life.py','routes.py')])
    check_snapshot(LOCK)
    if args.stage!='plan':
        rows = run_jobs(run,batches(args.stage,True),args.workers)
        csvout(OUT/f'life-{args.stage}.csv',rows)


if __name__=='__main__':
    main()
