"""Read-only 002-G audit. Run python check_life.py [seed ...]."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from types import SimpleNamespace

from world import (BASE, BLOCK, CFG, DAY, OUT, RAW, SEEDS, Grove, Meadow,
                   bind, f, gestures, grid, habitat, initial, key, np, write_csv)

# Keep the original weather clock and geometry. Bind only the new trace length.
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location('meadow_audit', f.HERE/'audit.py')
audit = module_from_spec(spec)
spec.loader.exec_module(audit)
body = bind(audit.body, LENGTH=BLOCK)
courtyard = bind(audit.courtyard, LENGTH=BLOCK)
equal = np.testing.assert_array_equal
close = np.testing.assert_allclose
ticks = np.arange(226*DAY-f.BASE)
sky = np.array(list(habitat._SKY), int)[(ticks//24+ticks//(7*DAY)) % 42]


class Baseline(Meadow):
    """Original 002-F decision and step, with only the extended reach table."""
    def play(self, mask, draw):
        return gestures(self.width)(self, mask, draw)


def replay(p, z, note, state, forecast):
    rows = np.unique([0, len(p.ids)//2, np.argmax((note[:, :DAY, 3]>=0).sum(1))])
    old, new = p.select(rows), p.select(rows)
    old.__class__ = Baseline
    old.log = np.full((len(rows), DAY, 5), -1, 'i1')
    old.scene = np.empty((len(rows), DAY, 4, 4), 'u1')
    old.record_start = p.tick
    equal(old.run(DAY), z[rows, :DAY])
    equal(old.log, note[rows, :DAY])
    equal(old.scene, state[rows, :DAY])
    equal(new.run(1), z[rows, :1])
    equal(new.forecast, forecast[rows, 0])
    equal(new.latest, note[rows, 0])
    return len(rows)


# Independently enumerate the constant, singles and pairs for each past date.
terms = [()] + [tuple(d*7+i for i in term) for d in range(6)
                for size in (1, 2) for term in combinations(range(7), size)]
left, right = np.array([(term+(-1,-1))[:2] for term in terms]).T
models = np.arange(len(terms))


def codes(mem):
    flat = np.column_stack((mem.reshape(len(mem), 42), np.zeros(len(mem), int)))
    return flat[:, left]*3+flat[:, right]


def predictions(mind, rows, forecast, drop, pick):
    # Repeat the entire prediction after each present act has been removed.
    mem = mind.recent[rows].reshape(-1, 6, 7)
    person = rows.repeat(4)
    actions = mem[:, :, :4].reshape(-1, 24)
    i, a = np.where(actions == 1)
    edits = mem[i].copy()
    edits[np.arange(len(i)), a//4, a%4] = 0
    state = codes(np.concatenate((mem, edits)))
    index = np.r_[person, person[i]]
    for c in range(2):
        score = mind.link_score[index, c]
        w = np.exp(score-score.max(1, keepdims=True))
        count = mind.link_count[index[:, None], c, models, state]
        prob = ((count[..., 1]+1)/(count.sum(2)+2)*w).sum(1)/w.sum(1)
        orig = prob[:len(mem)]
        delta = np.zeros_like(actions, float)
        delta[i, a] = orig[i]-prob[len(mem):]
        best = np.maximum(0, delta.max(1))
        choice = pick[rows, :, c].ravel()
        close(forecast[rows, :, c].ravel(), orig, atol=1e-12, rtol=0)
        close(drop[rows, :, c].ravel(), best, atol=1e-12, rtol=0)
        assert ((choice >= -1) & (choice < 24)).all()
        assert (best[choice < 0] <= 1.01e-12).all()
        chosen = np.flatnonzero(choice >= 0)
        equal(actions[chosen, choice[chosen]], 1)
        close(delta[chosen, choice[chosen]], best[chosen], atol=1e-12, rtol=0)


def memory(p, q, records, first, forecast, drop, pick):
    mind = SimpleNamespace(**{name:getattr(p, name).copy() for name in
                             ('recent','when','link_count','link_score','exposures')})
    sample = np.unique([0, len(p.ids)//2, len(p.ids)-1, np.argmax((first>=0).sum((1,2,3)))])
    for d in range(28):
        predictions(mind, sample, forecast[:, d], drop[:, d], pick[:, d])
        for j in range(4):
            rows = np.flatnonzero(records[:, d, j, 4] != 2)
            if not len(rows):
                continue
            state = codes(mind.recent[rows, j])
            for c in range(2):
                y = records[rows, d, j, 5+c, None]
                ix = rows[:, None], c, models, state
                counts = mind.link_count[ix]
                mass = (mind.link_count[ix+(y,)]+1)/(counts.sum(2)+2)
                mind.link_score[rows, c] += np.log(mass)
                mind.link_count[ix+(y,)] += 1
            mind.exposures[rows] += 1
        for field, stream in ((mind.recent, records), (mind.when, first)):
            field[:, :, 1:] = field[:, :, :-1].copy()
            field[:, :, 0] = stream[:, d]
    for name, value in vars(mind).items():
        if name == 'link_score':
            close(q.link_score, value, atol=1e-10, rtol=0)
        else:
            equal(getattr(q, name), value)
    return len(sample)*28*4*2


def segment(p, q, b, data, blooms):
    n = len(p.ids)
    assert q.tick == p.tick+BLOCK == BASE+b*BLOCK
    assert q.width == p.width == (69 if b<=2 else 77)
    assert (q.seed, q.arm, q.mode, q.burn) == (p.seed, p.arm, 'steady', .5)
    assert q.alive.all() and (q.death == -1).all()
    for obj in (q,q.y):
        for name, value in vars(obj).items():
            if isinstance(value,np.ndarray) and value.dtype.kind == 'f':
                assert np.isfinite(value).all(), name
    for name in ('ids','layout','delay','release','first','tree','stride','shift','sleep_tau'):
        equal(getattr(p, name), getattr(q, name))
    for name in ('ids','layout','delay','release'):
        equal(data[name], getattr(p, name))
    equal(data['start'], p.y.pos)
    equal(data['initial_state'], p.estate)
    z, note, state = (data[name] for name in ('trace','note','state'))
    assert z.shape == (n,BLOCK,16) and note.shape == (n,BLOCK,5) and state.shape == (n,BLOCK,4,4)
    act, prev = body(p, q, z)
    r, t = audit.choices(p, z, note, act, prev)
    courtyard(p, q, state, note, r, t, sky)
    equal(q.latest, note[:, -1])
    g = grid(p.width)
    site = np.full(p.width**2, -1)
    for j, (x,y) in enumerate(f.CFG['centers']):
        site[abs(g.X-x)+abs(g.Y-y)<=3] = j
    sight = np.full((n,28,4), DAY, int)
    who, when = np.where((act != 13) & (site[prev] >= 0))
    np.minimum.at(sight, (who, when//DAY, site[prev[who, when]]), when%DAY)
    seen = sight < DAY
    sight[~seen] = -1
    first = np.full((n,28,4,4), DAY, int)
    j, k = note[r,t,0], note[r,t,3]
    np.minimum.at(first, (r,t//DAY,j,k), t%DAY)
    first[first == DAY] = -1
    assert (seen[r,t//DAY,j] & (sight[r,t//DAY,j] <= t%DAY)).all()
    # Group each activity's outcomes by day. The last four entries in
    # chronological order are the K1 sensor memory at the next dawn.
    history = data['finger']
    equal(history[:,0],p.finger)
    groups = np.arange(n*16*28)
    activity = ((r*28+t//DAY)*4+j)*4+k
    labels = np.r_[groups.repeat(4),activity]
    outcomes = np.r_[history.ravel(),note[r,t,4]*2-1]
    ends = np.bincount(labels).cumsum()
    final = outcomes[np.argsort(labels,kind='stable')[ends[:,None]+np.arange(-4,0)]]
    equal(final.reshape(history.shape)[:,:-1],history[:,1:])
    equal(final.reshape(history.shape)[:,-1],q.finger)
    start = (b-1)*28
    dates = np.arange(start,start+28)
    gust = np.array([[np.random.default_rng([CFG['seed'],p.seed,int(i),int(d)+2]).random(4)<.30
                      for d in dates] for i in p.ids])
    shaken = first[np.arange(n),:,:,p.release]>=0
    blooms[np.arange(n)[:,None],dates+p.delay[:,None]] = gust | shaken
    wild = blooms[:, dates]
    equal(q.queue, blooms[:,start+28:start+32].transpose(0,2,1))
    equal(q.shaken, shaken[:,-1])
    # A first visit precedes every local contact. No hand action changes
    # whether an already-open bed is blooming in that same tick.
    bed = state[np.arange(n)[:,None,None], np.arange(28)[None,:,None]*DAY+sight, np.arange(4), 0]%10 == 4
    visible = np.where(seen[...,None], np.stack((gust,bed,wild),axis=-1), 2)
    equal(data['visible'], visible)
    records = np.concatenate((first>=0, visible), axis=3)
    equal(q.record, records[:,-1])
    forecast, drop, pick = (data[name] for name in ('forecast','drop','pick'))
    assert ((forecast>0)&(forecast<1)&(drop>=0)&(drop<=forecast+1e-12)).all()
    assert ((pick>=-1)&(pick<24)).all()
    for name, value in [('gust',gust), ('wild',wild), ('first_touch',first), ('sight',sight)]:
        equal(data[name], value)
        equal(getattr(q,name), value[:,-1])
    for name, value in [('forecast',forecast), ('drop',drop), ('pick',pick)]:
        equal(getattr(q,name), value[:,-1])
    checked = memory(p,q,records,first,forecast,drop,pick)
    replayed = replay(p,z,note,state,forecast)
    return dict(seed=p.seed,arm=p.arm,part=b,paths=n,ticks=n*BLOCK,touches=len(t),
                seen=seen.sum(),unseen=(~seen).sum(),predictions=checked,k1_days=replayed)


def check(seed):
    results = []
    for arm in CFG['arms']:
        p = initial(seed,arm)
        n = len(p.ids)
        if arm == CFG['arms'][0]:
            ids = p.ids.copy()
            assert len(np.unique(ids)) == n
        equal(p.ids, ids)
        equal(p.release,[np.random.default_rng([CFG['seed'],seed,int(i),0]).integers(4) for i in ids])
        equal(p.delay,[np.random.default_rng([CFG['seed'],seed,int(i),1]).choice([3,4]) for i in ids])
        assert not (p.queue.any() or p.exposures.any() or p.link_count.any() or p.link_score.any())
        assert (p.recent == 2).all() and (p.when == -1).all()
        blooms = np.zeros((n,116,4),bool)
        for b in range(1,5):
            if b == 3:
                p.expand(77)
            token = key(seed,arm)
            q = Grove.load(RAW/f'end{114+28*b}-{token}')
            with np.load(RAW/f'part{b}-{token}') as data:
                results.append(segment(p,q,b,data,blooms))
            p = q
        p.select([0]).run(1)
        print(seed,arm,n,'ok',flush=True)
    return results


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert DAY == 144 and BASE == 114*DAY and BLOCK == 28*DAY and f.BASE == 86*DAY
    seeds = list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for group in pool.map(check,seeds) for row in group]
    path = OUT/'check_life.csv'
    if path.exists() and seeds != SEEDS:
        with path.open(encoding='utf-8-sig',newline='') as prior:
            rows.extend(row for row in csv.DictReader(prior) if int(row['seed']) not in seeds)
    rows.sort(key=lambda r:(SEEDS.index(int(r['seed'])),CFG['arms'].index(r['arm']),int(r['part'])))
    write_csv(path,rows)
