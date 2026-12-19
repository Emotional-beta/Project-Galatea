"""Additional held-forward capacity test. No retrospective filling of the extra four slots."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from echo import DAY, CFG, OUT, SEEDS, np, w, mem
from moment import Moment, DEST, STEPS, Witness, respond
from compact import tiny_load, tiny_save
from continuity import same_state
from outcomes import GROUPS, interval, pack
from witness import evidence, choose, rebuild

FORWARD=OUT/'forward'
STORAGE=OUT/'next'


def check_rules():
    rule,cell,front=np.indices((len(mem.SPECS),len(mem.PUBLIC),4)).reshape(3,-1)
    n=len(rule)
    table=np.random.default_rng(1805).integers(0,256,(n,2,19),dtype='u1')
    table[:,0,0]=rule
    table[:,1,0]=rule[::-1]
    table[::7,:,1:]=255
    past=np.broadcast_to(mem.PUBLIC[cell,None],(n,7)).astype('u1')
    view=mem.BITS[front,:2]
    slim=mem.reduce_counts(table)
    full=mem.associates(table,past,view,True)
    tiny=mem.associates(slim,past,view,True)
    np.testing.assert_array_equal(tiny,full)
    np.testing.assert_array_equal(mem.reduce_counts(table),slim)
    print(n,'context/view tests passed, two channels',flush=True)


def upgrade(p):
    """In-place conversion for a loaded 16-episode Echo or Moment checkpoint."""
    if p.film.shape[1]!=16 or p.wire.shape[2]!=19:
        raise ValueError('Expected 16 episodes and 9 contexts')
    assert ((p.book==0)|(p.book>=128)).all()
    p.wire=mem.reduce_counts(p.wire)
    p.film=np.pad(p.film,((0,0),(0,4),(0,0)),constant_values=mem.EMPTY)
    assert sum(getattr(p,k).nbytes for k in mem.FIELDS)==114*len(p.ids)
    return p


def run(job):
    s,a=job
    key=w.key(s,a)
    p=upgrade(Moment.load(DEST/f'end296-{key}'))
    assert p.tick==296*DAY
    tape=p.observer=Witness(p)
    for _ in range(STEPS):
        p.step()
    del p.observer
    assert p.tick==310*DAY and p.alive.all()
    np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent,rtol=0,atol=1e-7)
    np.testing.assert_array_equal(p.y.at,p.startAt+600*p.tick)
    archive=STORAGE/f'end310-{key}'
    tiny_save(p,archive)
    q=tiny_load(archive)
    same_state(p,q)
    tape.save(p,key,FORWARD)
    if s==w.CFG['example']:
        np.testing.assert_array_equal(p.run(DAY),q.run(DAY))
        same_state(p,q)
        return None
    raw=FORWARD/f'run-{key}'
    with np.load(raw) as file:
        keep=file['t']>=mem.H*DAY
        r,t,j,film,past,win,before,now=[file[name][keep] for name in
                            ('r','t','j','film','past','win','before','now')]
    first,count,tactile=evidence(tape.note,tape.hand)
    truth=rebuild(first,tactile,r,t,20)
    np.testing.assert_array_equal(film,truth)
    assert (tape.images[r,t-1]==before).all() and (before>>3==j).all()
    assert (tape.images[r,t]==now).all() and (now>>3==j).all()
    d=t//DAY
    assert np.array_equal(tape.onset[r,d,j],t%DAY)
    lag,kind=p.delay[r],p.release[r]
    key=r,d-lag,j,kind
    own=count[key]>0
    wind=tape.gust[r,d-lag,j]
    assert np.array_equal(own|wind,(now&4)>0)
    good=own&~wind
    expected=(d-lag)*DAY+first[key]
    target=np.column_stack((16*lag+4*j+kind,first[key],tactile[r,expected]))
    large=choose(film,win)
    np.testing.assert_array_equal(large,tape.picks[r,t])
    np.testing.assert_array_equal(respond(before,now,film,p.wire[r],past),win)
    small=choose(film[:,:16],respond(before,now,film[:,:16],p.wire[r],past))
    result=dict(seed=np.full(len(t),s),id=p.ids[r],own=good,wind=wind)
    for size,ret in [(16,small),(20,large)]:
        result['ok'+str(size)]=(ret==target).all(1)&good
        result['retained'+str(size)]=(film[:,:size]==target[:,None]).all(2).any(1)&good
        result['fired'+str(size)]=ret[:,0]!=mem.EMPTY
    return result


def main():
    stamp=perf_counter()
    check_rules()
    FORWARD.mkdir(parents=True,exist_ok=True)
    STORAGE.mkdir(parents=True,exist_ok=True)
    jobs=[(s,a) for s in SEEDS for a in w.CFG['arms']]
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        data=[out for out in pool.map(run,jobs) if out is not None]
    rows,ci=[],[]
    for name,seeds in GROUPS.items():
        x=pack([d for d in data if d['seed'][0] in seeds])
        need=x['own']
        gain=x['ok20'].astype(int)-x['ok16']
        item=dict(group=name,eligible=need.sum(),kept16=x['retained16'].sum(),
                  hit16=x['ok16'].sum(),kept20=x['retained20'].sum(),hit20=x['ok20'].sum(),
                  gained=(gain>0).sum(),lost=(gain<0).sum(),outside=(~need).sum(),
                  other16=(x['fired16']&~need).sum(),other20=(x['fired20']&~need).sum())
        rows.append(item)
        if name in ('all','main',str(CFG['new'])):
            print(item,flush=True)
            ci.extend(dict(group=name,**row) for row in interval(x['seed']*100000+x['id'],
                       {'exact':(x['ok20'],need),'gain':(gain,need)}))
    w.write_csv(OUT/'reserve.csv',rows)
    w.write_csv(OUT/'reserve_paired.csv',ci)
    print('seconds',round(perf_counter()-stamp,2))


if __name__=='__main__':
    main()
