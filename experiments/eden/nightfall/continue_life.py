"""Read a complete personal continuation using only repository checkpoints.

from continue_life import resident, DAY
p = resident(27019, 'stable', 0)
print(p.body.tick // DAY, len(p.memo))
predictions = p.run(DAY)
p.save('my-next-day.npz')
"""
import sys
from pathlib import Path
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import COURSE, OUT, EXAMPLE, jobs, w, np, DAY
from life import tiny_load, BODY
from indexed import Indexed, DEST, ENTRY, EMPTY
from journal import PAGE
from learner import LIMIT, CAP, P, ANSWERS

MINDS = OUT/'minds'


def paths(seed,arm):
    if (seed,arm) not in jobs():
        raise KeyError((seed,arm))
    name = f'end366-{w.key(seed,arm)}'
    return BODY/name, MINDS/name


def batch(seed,arm):
    physical,mental = paths(seed,arm)
    with np.load(mental,allow_pickle=False) as file:
        m = dict(file)
    if sha256(physical.read_bytes()).hexdigest() != str(m['body_sha256']):
        raise ValueError('The mind and body must come from the same run')
    p = tiny_load(physical)
    assert (p.tick,p.seed,p.arm,p.width)==(366*DAY,seed,arm,117)
    np.testing.assert_array_equal(p.ids,m['ids'])
    assert m['memo'].dtype==PAGE and m['latest'].dtype==ENTRY
    return p,m


def choose(body,m,r):
    return Indexed(body.select([r]),'cap',m['weights'][r].copy(),m['eyes'][r].copy(),
        int(m['nights'][r]),m['memo'][r].copy(),m['latest'][r].copy())


def resident(seed,arm,identity):
    body,m = batch(seed,arm)
    rows = np.flatnonzero(body.ids==identity)
    if len(rows)!=1:
        raise KeyError((seed,arm,identity))
    return choose(body,m,int(rows[0]))


def export(seed,arm):
    physical,mental = paths(seed,arm)
    token = w.key(seed,arm)
    with np.load(COURSE/f'run-{token}') as study,np.load(DEST/f'cue-{token}') as idx:
        ids = study['ids']
        np.testing.assert_array_equal(ids,idx['ids'])
        assert np.diff(study['offsets']).min()>=LIMIT
        offsets = study['offsets'][1:,None]-np.arange(LIMIT,0,-1)
        spec = dict(ids=ids,weights=study['weights'][:,-1,CAP],eyes=study['eyes'][:,-1],
                    nights=study['nights'][:,-1],memo=study['pages'][offsets],
                    latest=idx['final_index'])
        ages = study['asleep'][:,-1]
        grids = idx['grid']
        neural = study['grid'][:,-1,:,:,ANSWERS.index('cap')]
    np.savez_compressed(mental,body_sha256=sha256(physical.read_bytes()).hexdigest(),**spec)
    body,mem = batch(seed,arm)
    np.testing.assert_array_equal(ages,body.asleep)
    for key in spec:
        np.testing.assert_array_equal(mem[key],spec[key])
    assert mem['weights'].shape==(len(ids),P) and mem['latest'].shape==(len(ids),84)
    old = mem['latest']['packed'].reshape(-1,12,7)
    np.testing.assert_array_equal(np.where(old==EMPTY,neural,old%16),grids)
    # Include one complete individual construction and all 84 queries per batch.
    one = choose(body,mem,0)
    predictions = np.array([[one.predict(x,e) for e in range(7)] for x in range(12)])
    np.testing.assert_array_equal(predictions[:,:,0],neural[0])
    np.testing.assert_array_equal(predictions[:,:,1],grids[0])
    return dict(seed=seed,arm=arm,paths=len(ids),first_id=ids[0],last_id=ids[-1],
        body=physical.name,body_bytes=physical.stat().st_size,mind_bytes=mental.stat().st_size,
        body_sha256=str(mem['body_sha256']),mind_sha256=sha256(mental.read_bytes()).hexdigest())


if __name__=='__main__':
    MINDS.mkdir(exist_ok=True)
    table = [export(*job) for job in jobs()]
    assert sum(row['paths'] for row in table if row['seed']!=EXAMPLE)==5088
    w.write_csv(OUT/'continuations.csv',table)
    p = resident(12301,'stable',609)
    q = Indexed.load(DEST/'609.npz')
    for field in ('weights','memo','eyes','latest'):
        np.testing.assert_array_equal(getattr(p,field),getattr(q,field))
    np.testing.assert_array_equal(p.run(DAY),q.run(DAY))
    print('Verified',len(table),'paired archives,',sum(r['mind_bytes'] for r in table),'mind bytes')
