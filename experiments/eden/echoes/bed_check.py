"""002-H. Score natural and bed-only recall against G's single deletions."""
from echo import CFG, DAY, OUT, RAW, START, T, mem, np, w
import bed

H = mem.H
assert H == bed.H
OFFSET = START - w.f.BASE
SKY = np.array([w.habitat.weather_at(OFFSET+t) for t in range(T)])


def history(run):
    """Recover planting and water actually delivered, checking the recorded state."""
    state = run['estate'].astype('i2')
    saved, note = run['state'], run['note']
    starts = np.empty((len(state), T//DAY, 4), 'u1')
    inputs = np.zeros((len(state), T, 4), 'u1')
    for t, sky in enumerate(SKY):
        if t % DAY == 0:
            starts[:, t//DAY] = state[:, :, 0]
        w.habitat.advance(state, OFFSET+t, sky)
        r = np.flatnonzero(note[:, t, 3] >= 0)
        if len(r):
            g, k = note[r, t, 0], note[r, t, 3]
            phase = state[r, g, 0] % 10
            plant = (phase == 0) | (phase == 5)
            release = (k == 1) & (state[r, g, 1] % 10 > 0)
            inputs[r, t, g] = np.where(k == 0, 1 + 2*plant, 2*release)
            effect = w.habitat.touch(state, r, g, k, OFFSET+t, sky)
            assert (effect == note[r, t, 4]).all()
        assert (state == saved[:, t]).all()
    return starts, inputs


def replay(seed, arm):
    token = w.key(seed, arm)
    with np.load(RAW/f'views-{token}') as v:
        t, seen = v['t'], v['seen']
        keep = (t >= H*DAY) & ((seen & 32) != 0)
        d, slot = divmod(t[keep], DAY)
        r, g, past, film, wire, win = (v[k][keep] for k in
                                       ('r', 'site', 'past', 'film', 'wire', 'win'))
        view = (seen[keep, None] >> np.arange(5, 7)) & 1
    # Frozen pre-learning memories. Only the two perceptions compete here.
    support = mem.associates(wire, past, view)
    actual, _ = mem.compete(film, g, support.max(1), CFG['threshold'])
    np.testing.assert_array_equal(actual, win)
    solo, peak = mem.compete(film, g, support[:, 0], CFG['threshold'])
    unfiltered, _ = mem.compete(film, g, support[:, 0], np.nextafter(0., 1.))
    addr = film[:, :, 0].astype(int)
    codes = np.where(((addr >> 2) & 3) == g[:, None], ((addr >> 4)-1)*4 + addr%4, -1)

    def choice(index):
        return np.where(index >= 0, codes[np.arange(len(index)), index], -1)

    with np.load(RAW/f'run-{token}') as run:
        ids = run['ids']
        starts, inputs = history(run)
    when = (d[:, None]-H)*DAY + np.arange(H*DAY)
    contacts = inputs[r[:, None], when, g[:, None]]
    previous = bed.SKY
    try:
        bed.SKY = SKY
        necessary = bed.remove(starts[r, d-H, g], contacts, d, slot)
    finally:
        bed.SKY = previous
    audit = OUT/'audit'
    audit.mkdir(exist_ok=True)
    np.savez_compressed(audit/f'bed-{token}', r=r, t=t[keep], j=g,
                        need=necessary.reshape(-1, H, 2))
    events = []
    for i, (pick, only, weak) in enumerate(zip(choice(win), choice(solo), choice(unfiltered))):
        required = bed.CODES.ravel()[necessary[i]]
        sowing = np.flatnonzero(contacts[i] == 3)
        sow = (H-1-sowing[-1]//DAY)*4 if len(sowing) else -1
        retained = sum(int(k in codes[i]) for k in required)
        events.append(dict(seed=seed, arm=arm, id=ids[r[i]], day=CFG['start']+1+d[i],
                           patch=g[i], slot=slot[i], wild=view[i, 1],
                           necessary=' '.join(map(str, required)), count=len(required),
                           retained=retained, actual=pick, solo=only, solo_peak=peak[i], sow=sow,
                           actual_hit=int(pick in required), solo_hit=int(only in required),
                           weak_hit=int(weak in required),
                           sow_hit=int(sow in required)))
    return events


def summarize(label, events):
    for wild in ('all', 0, 1):
        a = [e for e in events if wild == 'all' or e['wild'] == wild]
        pos = [e for e in a if e['count']]
        row = dict(group=label, wild=wild, blooms=len(a), positive=len(pos),
                   multiple=sum(e['count'] > 1 for e in pos),
                   needed=sum(e['count'] for e in pos), retained=sum(e['retained'] for e in pos),
                   available=sum(e['retained'] > 0 for e in pos))
        row['retained_rate'] = row['retained']/row['needed'] if row['needed'] else ''
        row['available_rate'] = row['available']/len(pos) if pos else ''
        row['solo_zero'] = sum(e['solo_peak'] == 0 for e in pos)
        row['solo_below'] = sum(0 < e['solo_peak'] < CFG['threshold'] for e in pos)
        row['solo_hit_if_positive'] = sum(e['weak_hit'] for e in pos)
        for name in ('actual', 'solo', 'sow'):
            hits = sum(e[name+'_hit'] for e in pos)
            row[name+'_hit'] = hits
            row[name+'_rate'] = hits/len(pos) if pos else ''
            row[name+'_wrong'] = sum(e[name] >= 0 for e in pos)-hits
            row[name+'_none'] = sum(e[name] < 0 for e in pos)
            row[name+'_false'] = sum(e[name] >= 0 and not e['count'] for e in a)
        yield row


if __name__ == '__main__':
    groups = {**w.GROUPS, **{str(s): [s] for s in (CFG['other'], CFG['new'])}}
    del groups[str(w.CFG['example'])]
    detail, summary = [], []
    for label, seeds in groups.items():
        events = [e for s in seeds for arm in w.CFG['arms'] for e in replay(s, arm)]
        detail.extend(events)
        summary.extend(summarize(label, events))
        print(label, len(events), flush=True)
    summary.extend(summarize('all', detail))
    w.write_csv(OUT/'bed.csv', summary)
    w.write_csv(OUT/'bed_events.csv', detail)
