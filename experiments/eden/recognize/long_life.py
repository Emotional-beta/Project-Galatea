"""003-E extended independent visits. Run plan, then initial and confirm or all.

Each completed segment has nine NPZ archives and a final digest receipt.
Daily partner and condition columns in raw are sampled at the 08:00 boundary.
All other time-indexed traces have the original ten-minute resolution.
"""
import argparse
from time import perf_counter

from e_life import (EA, OUT as E, CFG, DAY, STEPS, D, GuestHall, np, observations,
                    restore, gestures, specific, verify, token, readnp, indices, save,
                    batches, run_jobs, digest, snapshot, check_snapshot, csvout)
from d_life import continue_lamp
from c_life import action, continue_motion, f, update

OUT = E/'long'
LOCK = OUT/'LONG-plan.sha256'
PARTS = 6
ORIGIN = CFG['start']*DAY
assert ORIGIN + PARTS*STEPS == 800*DAY
EVENT_FIELDS = ('tick', 'mark', 'scene', 'y', 'condition')
FILES = ('body','minds','network','eyes','lamps','room','gesture','raw','events')


def merge_events(pieces):
    """Remove each person's padding independently before appending a segment."""
    merged = {k: pieces[0][k] for k in ('ids','marks','home','guest','group')}
    for piece in pieces[1:]:
        for key in merged:
            np.testing.assert_array_equal(piece[key], merged[key])
    merged['excluded'] = sum(p['excluded'] for p in pieces)
    sizes = sum((p['tick'] >= 0).sum(1) for p in pieces)
    for key in EVENT_FIELDS:
        out = np.full((len(sizes), sizes.max()), -1, pieces[0][key].dtype)
        for i, size in enumerate(sizes):
            out[i, :size] = np.concatenate([p[key][i, p['tick'][i] >= 0] for p in pieces])
            if key == 'tick':
                assert (np.diff(out[i, :size]) > 0).all()
        merged[key] = out
    return merged


def segment(seed, arm, source, folder, steps, expected_begin):
    name = token(seed,arm)
    p, minds, eyes, network, lamp, room = restore(seed, arm, source)
    assert p.tick == expected_begin
    prior = None
    if source != D:
        prior = readnp(source/'gesture'/name)
        indices(seed, p.ids, prior['ids'])
        assert prior['tick'] == p.tick
    tape = GuestHall(p, steps, eyes, prior=room)
    if prior is not None:
        np.testing.assert_array_equal(room['desk_partner_id'], p.ids[tape._previous])
        np.testing.assert_array_equal(tape.switched[:,0],
                                      room['desk_partner_id'] != p.ids[tape.partner[:,0]])
    tape.advance(p)
    verify(p, tape)
    assert p.tick == expected_begin + steps and p.alive.all()
    events = observations(seed, tape)
    if source == D and steps == STEPS:
        original = readnp(E/'events'/'guest'/name)
        assert original.keys() == events.keys()
        for key in events:
            np.testing.assert_array_equal(original[key], events[key], err_msg=key)
        with np.load(E/'raw'/'guest'/name, allow_pickle=False) as old:
            for key in ('switched', 'partner', 'condition'):
                np.testing.assert_array_equal(old[key], getattr(tape, key))

    # Same state updates as save_main. Keep only the selected physical traces.
    extra = specific(tape)
    act = action(tape.trace, tape.note)
    minds, _ = f.advance(p, minds, tape)
    f.save(p, minds, folder, name)
    personal, _ = update(tape.begin, tape.view, extra, eyes)
    save(folder/'eyes'/name, ids=p.ids, mate=tape.mate, side=tape.side, marks=tape.marks,
         h=tape.h, body_hash=digest(folder/'body'/name), **personal)
    save(folder/'network'/name, **continue_motion.advance(network, tape.view, act, tape.begin))
    save(folder/'lamps'/name, **continue_lamp(lamp, tape.signals(), tape.begin))
    saved = tape.state(p.ids, tape.begin, extra, room)
    np.testing.assert_array_equal(saved['desk_partner_id'], p.ids[tape.partner[:,-1]])
    save(folder/'room'/name, **saved)
    gestures(tape, events, folder, name, prior)
    save(folder/'events'/name, **events)
    save(folder/'raw'/name, ids=p.ids, begin=tape.begin, pos=tape.before_position,
         act=act, specific=extra, partner=tape.partner[:,::DAY], condition=tape.condition[:,::DAY],
         **{k: getattr(tape, k) for k in ('free','slot','shape','cue','intent','picture','seen',
                                         'won','remaining','switched','marks','group','table_side')})
    return events


def complete(folder, name, parent, tick):
    """A partial write, a different plan or a broken parent invalidates this suffix."""
    receipt = folder/'complete'/name
    if not receipt.is_file():
        return False
    data = readnp(receipt)
    return (data['parent'].item() == parent and data['tick'].item() == tick and
            all((folder/k/name).is_file() and digest(folder/k/name) == data[k].item()
                for k in FILES))


def run(job):
    seed, arm = job
    check_snapshot(LOCK)
    name = token(seed, arm)
    parent = digest(LOCK)
    pieces = []
    source = D
    stamp = perf_counter()
    resumed = size = 0
    for number in range(1, PARTS+1):
        folder = OUT/'checkpoints'/str(number)
        end = ORIGIN + number*STEPS
        receipt = folder/'complete'/name
        if complete(folder, name, parent, end):
            events = readnp(folder/'events'/name)
            resumed += 1
        else:
            events = segment(seed, arm, source, folder, STEPS, end-STEPS)
            save(receipt, parent=parent, tick=end, **{k: digest(folder/k/name) for k in FILES})
        pieces.append(events)
        parent = digest(receipt)
        source = folder
        size += receipt.stat().st_size + sum((folder/k/name).stat().st_size for k in FILES)
        print(name, 'day', end//DAY, 'seconds', round(perf_counter()-stamp, 1), flush=True)
    data = merge_events(pieces)
    path = OUT/'events'/name
    save(path, **data)
    return dict(seed=seed, arm=arm, n=len(data['ids']), days=PARTS*CFG['days'],
                resumed=resumed, observed=int((data['tick']>=0).sum()), excluded=int(data['excluded'].sum()),
                archive_bytes=size+path.stat().st_size, event_hash=digest(path),
                seconds=round(perf_counter()-stamp,2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers', type=int, default=CFG['workers'])
    args = parser.parse_args()
    if args.stage == 'plan' and not LOCK.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        snapshot(LOCK, [EA/k for k in ('LONG.md','long_life.py','config.json',
                                        'e_life.py','visits.py','cues.py')])
    check_snapshot(LOCK)
    if args.stage != 'plan':
        rows = run_jobs(run, batches(args.stage), args.workers)
        csvout(OUT/f'life-{args.stage}.csv', rows)


if __name__ == '__main__':
    main()
