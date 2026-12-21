"""003-D. Extend C's physical loop by six shared cells, with a separate private address at each door."""
import argparse
from time import perf_counter
from room import (np, ROOT, BASE, G, DAY, D, DOORS, ENTRY, CFG, T, Hall, TURN, IDLE, action, readnp)
from c_life import (OUT as C, f, start, GROUPS, ARMS, EXAMPLE, token, save, digest,
                    snapshot, check_snapshot, run_jobs, csvout, save_daily, indices, learning)
OUT = ROOT/'results'
LOCK = OUT/'D-plan.sha256'


def initial(seed,arm,folder=C):
    p,m,state,network = start(seed,arm,folder)
    lamp = readnp(folder/'lamps'/token(seed,arm))
    indices(seed,p.ids,lamp['ids'])
    assert p.tick == lamp['tick']
    return p,m,state,network,lamp


def continue_lamp(lamp,events,begin):
    np.testing.assert_array_equal(lamp['wiring'],events['wiring'])
    assert lamp['tick'] == begin
    r = np.arange(len(events['site']))
    j = lamp['tail_site']
    matched = (j>=0) & (j==events['site'][:,0])
    outcome = np.where(matched,lamp['tail_beam'][r,j],-1).astype('i1')
    data = [np.column_stack((a,events[k])) for a,k in
            ((j,'site'),(lamp['tail_cues'],'cues'),(outcome,'outcome'))]
    log,state = learning.run(*data,data[0].shape[1],initial=lamp,begin=begin-1)
    np.testing.assert_array_equal(log['learned'],(data[2]>=0).sum(1))
    return dict(ids=lamp['ids'],tick=begin+events['site'].shape[1],tail_site=events['site'][:,-1],
                tail_cues=events['cues'][:,-1],tail_beam=events['beam'][:,:,-1],
                wiring=events['wiring'],**state)


def specific(t):
    code = np.where(t.hit,20,action(t.trace,t.note)).astype('i1')
    code[t.enter] = 21
    indoor = t.intent>=0
    code[indoor] = t.intent[indoor]+22
    return code


def verify(p,t):
    pos = t.before_position
    after = t.trace[:,:,0].astype(int)
    assert ((after>=BASE)&(pos<BASE) == t.enter).all()
    np.testing.assert_array_equal(after[t.enter],ENTRY[(pos[t.enter]==DOORS[1]).astype(int)])
    inside = pos>=BASE
    assert (t.obs[inside] == -1).all()
    assert (t.view[inside] == -1).all()
    assert (t.note[inside] == -1).all()
    np.testing.assert_array_equal(t.intent>=0,inside&t.free)
    walk = (t.intent>=0) & (t.intent<4)
    np.testing.assert_array_equal(after[walk],D[pos[walk],t.intent[walk]])
    touched = t.intent==TURN
    assert (t.near[touched] & (t.remaining[touched]==0)).all()
    assert not (t.won & ~touched).any()
    assert not (t.seen & ~inside).any()
    np.testing.assert_array_equal(after[:,-1], p.y.pos)
    assert (t.habit.sum()-t.habit0.sum()) == (t.intent>=0).sum()


def save_main(p,m,state,network,lamp,t,folder,name,events,extra,prior=None):
    z = save_daily(p,m,state,network,t,folder,name,extra)
    save(folder/'lamps'/name,**continue_lamp(lamp,events,t.begin))
    room = t.state(p.ids,t.begin,extra,prior)
    save(folder/'room'/name,**room)
    save(folder/'raw'/'relay'/name,**events)
    return z


def run(job):
    seed,arm,mode=job
    check_snapshot(LOCK)
    stamp=perf_counter()
    name=token(seed,arm)
    p,m,state,network,lamp=initial(seed,arm)
    assert p.tick==CFG['start']*DAY
    t=Hall(p,T,state,mode).advance(p)
    verify(p,t)
    extra=specific(t)
    if mode=='shared':
        z=save_main(p,m,state,network,lamp,t,OUT,name,t.signals(),extra)
    else:
        z=t.compressed()
    save(OUT/'raw'/mode/name,**z,**t.room_data(),final_pos=p.y.pos,alive=p.alive,
         specific=extra,high=p.first)
    duration=round(perf_counter()-stamp,2)
    print(mode,name,len(p.ids),duration,flush=True)
    return dict(seed=seed,arm=arm,mode=mode,persons=len(p.ids),survived=p.alive.sum(),
                lowest=t.trace[...,6].min(),entries=t.enter.sum(),won=t.won.sum(),seconds=duration,
                archive=digest(OUT/'raw'/mode/name))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers',type=int,default=CFG['workers'])
    parser.add_argument('--mode',choices=['shared','private','closed'])
    args=parser.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/n for n in ('d_life.py','public_floor.py','room.py','PROTOCOL.md','config.json')])
    check_snapshot(LOCK)
    if args.stage=='plan':
        return
    seeds=[]
    if args.stage in ('initial','all'):
        seeds.extend(GROUPS['initial']+[EXAMPLE])
    if args.stage in ('confirm','all'):
        seeds.extend(GROUPS['check']+GROUPS['replication'])
    for mode in ([args.mode] if args.mode else ['shared','private','closed']):
        jobs=[(s,a,mode) for s in seeds for a in ARMS if s!=EXAMPLE or mode=='shared']
        rows=run_jobs(run,jobs,args.workers)
        csvout(OUT/f'life-{args.stage}-{mode}.csv',rows)


if __name__=='__main__':
    main()
