"""004-A. Read the actual 003-G boundary and trace examples back to its logs."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EDEN = ROOT.parent
sys.path.insert(0, str(EDEN / 'unmet'))
from g_life import (OUT, DAY, EXAMPLE, GROUPS, ARMS, batches, digest, np, readnp,
                    restore, token, snapshot, check_snapshot, csvout)
from common import pairs
from room import orientation
from late_scenes import clock

INDEX = EDEN / 'window/results/continuations.csv'
PARTS = 'body minds eyes network lamps room gesture'.split()
END = 632 * DAY
RESULT = ROOT / 'results'
LOCK = RESULT / 'entry.sha256'
SOURCES = [ROOT / 'PROTOCOL.md', Path(__file__).resolve(), INDEX] + [
    EDEN / name for name in ('unmet/g_life.py', 'afterwork/workshop.py', 'recognize/e_life.py',
                             'recognize/cues.py', 'table/room.py', 'table/d_life.py',
                             'window/common.py', 'window/late_scenes.py', 'days/daylife.py',
                             'origin/rebuild.py', 'meadow/meadow.py', 'echoes/echo.py')]
equal = np.testing.assert_array_equal


def load(row, seed, arm):
    name = token(seed, arm)
    assert row['filename'] == name and int(row['tick']) == END == 91008
    for key in PARTS:
        path = (INDEX.parent / row[key]).resolve()
        assert path == OUT / key / name and digest(path) == row[key+'_sha256'], path
    p, minds, eyes, net, lamps, room = restore(seed, arm, OUT)
    gesture = readnp(OUT / 'gesture' / name)
    assert (p.seed, p.arm, p.tick, p.width, p.burn, p.stride, p.mode) == (
        seed, arm, END, 117, .5, 8, 'steady')
    assert p.alive.all() and (p.y.energy > 0).all()
    assert len(p.ids) == int(row['people']) == len(np.unique(p.ids))
    assert sha256(p.ids.astype('<i8').tobytes()).hexdigest() == row['ids_sha256']
    equal(p.y.at, 96000 + END * 600)
    for part in (minds, eyes, net, lamps, room, gesture):
        equal(part['ids'], p.ids)
        if 'tick' in part:
            assert part['tick'] == END
    mate, side, a = pairs(seed, p.ids)
    equal(eyes['mate'], mate)
    equal(eyes['side'], side)
    equal(room['table_side'], orientation(seed, p.ids, a, mate))
    for field in ('pattern', 'cool', 'stored'):
        equal(room[field][a], room[field][mate[a]])
    assert np.isin(eyes['pending']['tick'], [-1, END-1]).all()
    equal(net['pending'], net['tail_view'][:, -1, 2] >= 0)
    assert (room['cool'][room['stored']] > 0).all()
    info = dict(file=name, people=len(p.ids), tick=p.tick, age_s=int(p.y.at[0]),
                energy_min=p.y.energy.min(), energy_max=p.y.energy.max(),
                pending_food=(p.pending >= 0).sum(), pending_eyes=(eyes['pending']['tick'] >= 0).sum(),
                pending_motion=net['pending'].sum(), lamp_tail=(lamps['tail_site'] >= 0).sum(),
                stored_pairs=(room['stored'] & a).sum(), ids_sha256=row['ids_sha256'])
    return p.ids, mate, room, gesture, info


def examples(ids, mate, room, gesture):
    pages = room['pages']
    for i, j in zip(*np.nonzero((gesture['pages']['y'] == 1) &
                               (gesture['pages']['tick'] >= 576*DAY))):
        tick = int(gesture['pages'][i, j]['tick'])
        own, other = pages[i], pages[mate[i]]
        a, b, c = [own[own['tick'] == tick+k] for k in (0, 1, 3)]
        d = other[other['tick'] == tick]
        if not all(map(len, (a,b,c,d))):
            continue
        a,b,c,d = a[0],b[0],c[0],d[0]
        if (d['won'] and a['action'] != 26 and a['mark'] >= 0 and
                b['picture'] != a['picture'] and c['available'] and c['mark'] < 0 and
                c['slot'] % 3 - 1 == room['table_side'][i] and 22 <= c['action'] <= 27):
            yield bool(c['won']), tick, int(ids[i]), int(ids[mate[i]])


def trace(group, turn, case):
    neg, seed, arm, who, partner = case
    name = token(seed, arm)
    raw = OUT / 'raw/main' / name
    evt = OUT / 'events/main' / name
    e = readnp(evt)
    with np.load(raw, allow_pickle=False) as f:
        z = {k:f[k] for k in ('begin','ids','mate','specific','remaining','picture','seen',
                              'near','slot','won','p_turn','free','energy')}
    equal(z['ids'], e['ids'])
    i, = np.flatnonzero(z['ids'] == who)
    m = z['mate'][i]
    t = -neg - int(z['begin'])
    col, = np.flatnonzero(e['tick'][i] == -neg)
    blend, = np.flatnonzero(e['models'] == 'blend')
    assert z['ids'][m] == partner and e['y'][i,col] == 1
    assert z['seen'][i,t] and z['won'][m,t] and z['specific'][i,t] != 26
    assert z['picture'][i,t+1] == (z['picture'][i,t]+1) % 8
    assert z['slot'][m,t+3] < 0 and z['near'][i,t+3] and z['free'][i,t+3]
    assert z['remaining'][i,t+3] == 0 and z['won'][i,t+3] == turn
    hashes = dict(raw_sha256=digest(raw), events_sha256=digest(evt))
    for k in range(t,t+4):
        tick = k + int(z['begin'])
        yield dict(group=group, turned=int(turn), file=name, observer=who, partner=partner,
                   tick=tick, time=clock(tick), slot=z['slot'][i,k], partner_slot=z['slot'][m,k],
                   sees=z['seen'][i,k], picture=z['picture'][i,k], cooldown=z['remaining'][i,k],
                   own=z['specific'][i,k], other=z['specific'][m,k], energy_end=z['energy'][i,k],
                   p_own=z['p_turn'][i,k], p_other_start=e['prob'][i,col,blend] if k==t else '',
                   **hashes)


def audit():
    check_snapshot(LOCK)
    with INDEX.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 42 and {(int(r['seed']), r['arm']) for r in rows} == set(batches('all',True))
    refs, cases, records = {}, {}, []
    for r in rows:
        seed, arm = int(r['seed']), r['arm']
        group = 'solo' if seed == EXAMPLE else next(
            k for k in ('initial','check','replication') if seed in GROUPS[k])
        ids, mate, room, gesture, info = load(r, seed, arm)
        equal(ids, refs.setdefault(seed, ids.copy()))
        records.append(dict(group=group, **info))
        if seed != EXAMPLE:
            for turn, tick, who, partner in examples(ids, mate, room, gesture):
                case = (-tick, seed, arm, who, partner)
                key = (group, turn)
                cases[key] = min(cases.get(key, case), case)
    csvout(RESULT / 'entry.csv', records)
    scenes = [frame for key, case in sorted(cases.items()) for frame in trace(*key, case)]
    if scenes:
        csvout(RESULT / 'scenes.csv', scenes)
    print('files', len(rows)*len(PARTS), 'histories',sum(r['people'] for r in records),
          'cases',len(cases), 'next tick', END)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    if sys.argv[1:] == ['plan'] and not LOCK.exists():
        snapshot(LOCK, SOURCES)
    check_snapshot(LOCK)
    if len(sys.argv) == 1:
        audit()
