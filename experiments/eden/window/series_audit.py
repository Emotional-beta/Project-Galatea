"""Read the 002-I and 003-A..G main checkpoints. Run python -B series_audit.py.

Series hashes cover sorted 'sha256  path relative to eden\n' records. The
continuation paths are relative to the directory containing continuations.csv.
"""
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

from common import (f, np, DAY, OUT, ALL, ARMS, EXAMPLE, pairs, appearance, token,
                    readnp, digest, csvout)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'afterwork'))
from workshop import texture_history
from e_life import restore
from c_life import start as from_b
from d_life import initial as from_c
from motion import start as from_a
from room import orientation

STAGES = ('002-I','003-A','003-B','003-C','003-D','003-E','003-F','003-G')
FOLDERS = ('nightfall','window','response','relay','table','recognize','afterwork','unmet')
DAYS = (366,380,408,436,464,520,576,632)
MODES = ('','','live','','shared','main','main','main')
PARTS = ('body','minds','eyes','network','lamps','room','gesture')
equal = np.testing.assert_array_equal


def summaries(folder, k):
    mode = '-'+MODES[k] if k in (2,4,5) else ''
    paths = ([folder/'continuations.csv'] if not k else
             [folder/f'life-{phase}{mode}.csv' for phase in ('initial','confirm')])
    rows = {}
    for path in paths:
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                key = int(row['seed']), row['arm']
                assert key not in rows and row.get('mode', MODES[k]) == MODES[k]
                rows[key] = row
    assert set(rows) == {(s,a) for s in ALL+[EXAMPLE] for a in ARMS}
    return rows


def load(k, seed, arm, folder):
    name = token(seed,arm)
    if k == 0:
        return f.load(seed,arm)
    if k == 1:
        return from_a(seed,arm)
    if k == 2:
        return from_b(seed,arm,folder)
    if k == 3:
        return from_c(seed,arm,folder)
    states = restore(seed,arm,folder)
    return states if k == 4 else states+(readnp(folder/'gesture'/name),)


def verify_states(k, seed, arm, state, previous):
    p, minds = state[:2]
    n, tick = len(p.ids), DAYS[k]*DAY
    assert (p.seed,p.arm,p.tick,p.mode,p.width,p.burn,p.stride) == (seed,arm,tick,'steady',117,.5,8)
    assert p.alive.all() and p.coupled.all() and p.retuned and (p.y.energy > 0).all()
    assert (p.y.energy <= 96).all() and n == len(np.unique(p.ids))
    equal(p.y.at, p.startAt+tick*600)
    equal(p.spent, np.full(n,tick*.5))
    np.testing.assert_allclose(p.y.energy, p.startE+p.totalgain-p.spill-p.spent, rtol=0, atol=1e-7)
    if seed == EXAMPLE:
        equal(p.ids,[609])
    for part in state[1:]:
        equal(part['ids'], p.ids)
        if 'tick' in part:
            assert part['tick'].item() == tick
        if 'pages' in part:
            assert part['pages'].shape == (n,96) and (part['pages']['tick'] < tick).all()
    assert minds['memo'].shape == (n,96) and np.isfinite(minds['weights']).all()
    pages = minds['memo']
    assert (pages['origin'] <= pages['end']).all() and (pages['end'] < tick).all()
    assert (pages['end'][:,1:] >= pages['end'][:,:-1]).all()
    assert (minds['latest']['end'] < tick).all() and (minds['eyes'][:,:,[0,2]] < tick).all()
    last = pages[:,-1]
    entry = minds['latest'][np.arange(n),last['old']*7+last['event']]
    equal(entry['end'], last['end'])
    equal(entry['packed'], last['site']*16+last['new'])
    if not k:
        return
    old = previous[0]
    for key in ('ids','tree','layout','first','startAt','startE'):
        equal(getattr(old,key),getattr(p,key))
    equal(minds['nights']-previous[1]['nights'], p.sleep_onset-old.sleep_onset)
    mate, side, a = pairs(seed, p.ids)
    eyes = state[2]
    equal(eyes['mate'],mate)
    equal(eyes['side'],side)
    equal(eyes['marks'],appearance(seed,p.ids))
    assert np.isin(eyes['pending']['tick'], [-1,tick-1]).all()
    assert (eyes['pages']['tick'] < tick-1).all() and (eyes['sleep'] < tick).all()
    if k >= 2:
        net = state[3]
        equal(net['pending'], net['tail_view'][:,-1,2] >= 0)
        assert net['weights'].shape == (n,47,7) and np.isfinite(net['weights']).all()
        offsets = net['offsets']
        assert offsets[0] == 0 and offsets[-1] == len(net['keys']) == len(net['counts'])
        equal(np.diff(np.r_[0, net['counts'].sum(1).cumsum()][offsets]), 4*net['learned'])
        if k > 2:
            assert (net['learned'] >= previous[3]['learned']).all()
    if k >= 3:
        lamp = state[4]
        assert (lamp['pages']['tick'] < tick-1).all()
        assert np.isfinite(lamp['weights']).all()
        if k > 3:
            equal(lamp['wiring'],previous[4]['wiring'])
            assert (lamp['counts'] >= previous[4]['counts']).all()
    if k >= 4:
        room = state[5]
        assert 'desk_partner_id' not in room
        equal(room['table_side'], orientation(seed,p.ids,a,mate))
        for key in ('cool','pattern'):
            equal(room[key][a],room[key][mate[a]])
        if k > 4:
            assert (room['habit'] >= previous[5]['habit']).all()
    if k >= 5:
        gesture = state[6]
        assert np.isfinite(gesture['weights']).all() and np.isfinite(gesture['blind']).all()
        equal(gesture['counts'].sum(1),gesture['scenes'].sum(1))
        equal(gesture['counts'].sum((1,2))%96,gesture['head'])
        if k > 5:
            assert (gesture['counts'] >= previous[6]['counts']).all()
    if k >= 6:
        equal(room['stored'][a],room['stored'][mate[a]])
        assert (room['cool'][room['stored']] > 0).all()
        hist = texture_history(n, room)
        rows, keys = np.nonzero(hist.reshape(n,-1))
        equal(room['texture_offsets'],np.r_[0,np.bincount(rows,minlength=n).cumsum()])
        equal(keys,room['texture_keys'])
        equal(hist.reshape(n,-1)[rows,keys],room['texture_counts'])
        equal(hist, texture_history(n,previous[5]) +
              (room['habit'][:,:,:6,:]-previous[5]['habit'][:,:,:6,:])[:,:,:,None,:] *
              (np.arange(16) == eyes['marks'][mate,None])[:,None,None,:,None])


def verify_record(k, folder, name, row, state, previous, hashes):
    p = state[0]
    if not k:
        assert hashes['body'] == row['body_sha256'] and hashes['minds'] == row['mind_sha256']
        return
    assert int(row['survived']) == len(p.ids)
    if k == 1:
        for key in hashes:
            assert hashes[key] == row[key+'_sha256']
    if k == 3:
        for key in hashes:
            assert hashes[key] == row[key]
    path = folder/'raw'/MODES[k]/name
    field = ('','raw_sha256','digest','','archive','archive','hash','hash')[k]
    if field:
        assert digest(path) == row[field], path
    with np.load(path, allow_pickle=False) as z:
        assert int(z['begin']) == previous[0].tick
        equal(z['ids'],p.ids)
        equal(z['mate'],state[2]['mate'])
        pos = z['before_position' if k == 1 else 'pos']
        assert pos.shape == (len(p.ids),p.tick-previous[0].tick)
        equal(pos[:,0],previous[0].y.pos)
        if k == 1:
            equal(z['trace'][:,-1,0],p.y.pos)
        else:
            equal(z['energy'][:,-1],p.y.energy.astype('f4'))
            equal(z['h'],state[2]['h'])
            equal(z['view'][:,-2:],state[3]['tail_view'])
            equal(z['act'][:,-2:],state[3]['tail_act'])
            if k >= 3:
                equal(z['h0'],previous[2]['h'])
        if k >= 4:
            equal(z['final_pos'],p.y.pos)
            equal(z['table_side'],state[5]['table_side'])
            if k >= 5:
                equal(z['habit0'],previous[5]['habit'])
                equal(z['picture'][:,0],previous[5]['pattern'])
                equal(z['remaining'][:,0],previous[5]['cool'])
    if k >= 3:
        signals = path if k == 3 else folder/'raw'/'relay'/name
        with np.load(signals, allow_pickle=False) as z:
            equal(z['wiring'],state[4]['wiring'])
            equal(z['site'][:,-1],state[4]['tail_site'])
            equal(z['cues'][:,-1],state[4]['tail_cues'])
            equal(z['beam'][:,:,-1],state[4]['tail_beam'])
    if k >= 5:
        with np.load(folder/'events'/'main'/name, allow_pickle=False) as z:
            equal(z['ids'],p.ids)
            equal(z['home'],state[2]['mate'])
            old = previous[6]['counts'].sum((1,2)) if k > 5 else 0
            equal(old+z['learned'], state[6]['counts'].sum((1,2)))


def main():
    summaries_by_stage = [summaries(ROOT/d/'results',k) for k,d in enumerate(FOLDERS)]
    grouped = defaultdict(list)
    continuations = []
    for seed in ALL+[EXAMPLE]:
        reference = None
        for arm in ARMS:
            name = token(seed,arm)
            previous = None
            for k, stage in enumerate(STAGES):
                folder = ROOT/FOLDERS[k]/'results'
                row = summaries_by_stage[k][seed,arm]
                try:
                    state = load(k,seed,arm,folder)
                    p = state[0]
                    if reference is None:
                        reference = p.ids.copy()
                    equal(p.ids,reference)
                    verify_states(k,seed,arm,state,previous)
                    paths = {key:folder/key/(name if k else row['body'])
                             for key in PARTS[:len(state)]}
                    hashes = {key:digest(path) for key,path in paths.items()}
                    verify_record(k,folder,name,row,state,previous,hashes)
                except Exception as error:
                    raise RuntimeError(f'{stage} {name}') from error
                previous = state
                kind = 'example' if seed == EXAMPLE else 'paired'
                entries = [f'{hashes[key]}  {path.relative_to(ROOT).as_posix()}\n' for key,path in paths.items()]
                grouped[k,arm,kind].append((p.y.energy.copy(), entries, float(row.get('lowest',
                    row.get('min_energy',p.y.energy.min())))))
            info = dict(seed=seed,arm=arm,kind=kind,filename=name,people=len(p.ids),
                        id_min=int(p.ids.min()),id_max=int(p.ids.max()),
                        ids_sha256=sha256(p.ids.astype('<i8').tobytes()).hexdigest(),
                        day=632,tick=p.tick,next_day=633,width=p.width,mode=p.mode,burn=p.burn,
                        stride=p.stride,restore='e_life.restore(seed, arm, unmet_results) + gesture',
                        condition='Keep ID order, mate, pending observations and stored disc timer')
            for key,path in paths.items():
                info[key] = '../../'+path.relative_to(ROOT).as_posix()
                info[key+'_sha256'] = hashes[key]
            continuations.append(info)
        print('verified',seed,flush=True)
    series = []
    for (k,arm,kind), group in sorted(grouped.items()):
        energy = np.concatenate([x[0] for x in group])
        assert len(energy) == (1 if kind == 'example' else 1696)
        files = sorted(entry for _,entries,_ in group for entry in entries)
        series.append(dict(stage=STAGES[k],arm=arm,kind=kind,cohorts=len(group),people=len(energy),
                           alive=int((energy>0).sum()),day=DAYS[k],tick=DAYS[k]*DAY,
                           days_added=DAYS[k]-DAYS[k-1] if k else 0,
                           spent_each=DAYS[k]*DAY*.5,elapsed_seconds_each=DAYS[k]*DAY*600,
                           min_end_energy=energy.min(),mean_end_energy=energy.mean(),max_end_energy=energy.max(),
                           min_stage_energy=min(x[2] for x in group) if k else '',
                           archives=len(files),sha256=sha256(''.join(files).encode()).hexdigest()))
    csvout(OUT/'series.csv', series)
    csvout(OUT/'continuations.csv', continuations)


if __name__ == '__main__':
    main()
