"""002-G. Fixed-contact replay for the old flower beds only."""
from concurrent.futures import ProcessPoolExecutor

from world import CFG, RAW, OUT, GROUPS, DAY, BLOCK, key, np, write_csv, habitat

H = CFG['history']
DAYS = CFG['days']
OFFSET = (CFG['day_zero'] - 86) * DAY
# Encode exactly the same day/item pairs as the attribution readout.
CODES = np.arange(H)[:, None] * 4 + np.arange(2)
SKY = np.array([habitat.weather_at(OFFSET + t) for t in range(DAYS * DAY)])


def history(seed, arm):
    """Verify the uninterrupted state sequence and record actual bed inputs."""
    chunks = []
    for b in range(DAYS * DAY // BLOCK):
        with np.load(RAW / f'part{b+1}-{key(seed, arm)}') as z:
            if b == 0:
                ids = z['ids']
                state = z['initial_state'].astype('i2')
                starts = np.empty((len(ids), DAYS, 4), 'u1')
                inputs = np.zeros((len(ids), DAYS * DAY, 4), 'u1')
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['initial_state'], state)
            note, saved = z['note'], z['state']
            sight, bloom = z['sight'], z['visible'][..., 1]
            chunks.append((sight, bloom, z['pick'][..., 0], z['drop'][..., 0]))
        for k in range(BLOCK):
            step = b * BLOCK + k
            d, slot = divmod(step, DAY)
            if slot == 0:
                starts[:, d] = state[:, :, 0]
            t, sky = OFFSET + step, SKY[step]
            habitat.advance(state, t, sky)
            seen = sight[:, k // DAY] == slot
            assert ((state[:, :, 0][seen] % 10 == 4) == bloom[:, k // DAY][seen]).all()
            r = np.flatnonzero(note[:, k, 3] >= 0)
            if len(r):
                g, kind = note[r, k, 0], note[r, k, 3]
                first = sight[r, k // DAY, g]
                assert ((first >= 0) & (first <= slot)).all()
                # 1 = flower touch, 3 = planting touch, 2 = water delivered.
                phase = state[r, g, 0] % 10
                plant = (phase == 0) | (phase == 5)
                release = (kind == 1) & (state[r, g, 1] % 10 > 0)
                inputs[r, step, g] = np.where(kind == 0, 1 + 2*plant, 2*release)
                effect = habitat.touch(state, r, g, kind, t, sky)
                assert (effect == note[r, k, 4]).all()
            assert (state == saved[:, k]).all(), (seed, arm, step)
    return ids, starts, inputs, *(np.concatenate(a, axis=1) for a in zip(*chunks))


def remove(initial, contacts, days, slots):
    """One intact run and 12 single deletions. Water stock follows the intact run."""
    edits = np.r_[-1, CODES.ravel()]
    bed = np.repeat(initial[:, None], len(edits), axis=1)
    ticks = (days - H) * DAY
    result = np.empty_like(bed)
    # A garden's first observation precedes any of today's contacts there.
    for k in range(H * DAY + DAY // 2 + 1):
        if k % 12 == 0:
            rain = SKY[ticks + k] == 1
            bed[rain] = bed[rain] % 10 + 10
        if k % 72 == 0:
            phase = bed % 10
            wet = (bed >= 11) & (bed <= 13)
            bed[:] = np.where(phase == 5, 0, phase + (wet | (phase == 4)))
        if k >= H * DAY:
            if k % 72 == 0:
                now = slots // 72 == (k - H * DAY) // 72
                result[now] = bed[now]
            continue
        r = np.flatnonzero(contacts[:, k])
        if not len(r):
            continue
        wheel = (contacts[r, k] == 2)[:, None]
        code = 4 * (H - k // DAY - 1) + wheel
        old = bed[r]
        phase = old % 10
        plant = (~wheel) & ((phase == 0) | (phase == 5))
        changed = np.where(plant, old - phase + 1, phase + 10)
        bed[r] = np.where(edits == code, old, changed)
    assert (result[:, 0] % 10 == 4).all()
    return result[:, 1:] % 10 != 4


def replay(job):
    seed, arm = job
    ids, starts, inputs, sight, bloom, pick, drop = history(seed, arm)
    seen = sight >= 0
    opened = seen & (bloom == 1)
    r, d, g = np.where(opened & (np.arange(DAYS)[None, :, None] >= H))
    when = (d[:, None] - H)*DAY + np.arange(H*DAY)
    contacts = inputs[r[:, None], when, g[:, None]]
    necessary = remove(starts[r, d-H, g], contacts, d, sight[r, d, g])
    detail = []
    for i, (row, day, patch) in enumerate(zip(r, d, g)):
        required = CODES.ravel()[necessary[i]]
        choice = int(pick[row, day, patch])
        delta = float(drop[row, day, patch])
        def recent(mask):
            at = np.flatnonzero(mask)
            return int((H - 1 - at[-1] // DAY)*4) if len(at) else -1
        flower = recent(contacts[i] % 2 == 1)
        sow = recent(contacts[i] == 3)
        detail.append(dict(seed=seed, arm=arm, id=ids[row], day=day+CFG['day_zero']+1,
                           patch=patch, slot=sight[row, day, patch],
                           necessary=' '.join(map(str, required)), count=len(required),
                           long=int((required >= 4).any()), only_long=int(len(required)>0 and required.min()>=4),
                           pick=choice, drop=delta, hit=int(choice in required),
                           claim=int(delta >= CFG['threshold']), flower=flower, sow=sow,
                           flower_hit=int(flower in required), sow_hit=int(sow in required)))
    return len(ids), seen.sum((0, 2)), opened.sum((0, 2)), detail


def summarize(label, results):
    paths = sum(x[0] for x in results)
    seen, blooms = [np.sum([x[i] for x in results], axis=0) for i in (1, 2)]
    events = [e for *_, part in results for e in part]
    periods = [('first_week', 0, 7), ('all', H, DAYS)]
    periods.extend((i+1, max(H, d), d+CFG['segment']) for i, d in enumerate(range(0, DAYS, CFG['segment'])))
    for part, lo, hi in periods:
        a = [e for e in events if lo < e['day']-CFG['day_zero'] <= hi]
        row = dict(group=label, part=part, first=lo+CFG['day_zero']+1, last=hi+CFG['day_zero'], paths=paths,
                   garden_days=paths*4*(hi-lo), seen=seen[lo:hi].sum(), blooms=blooms[lo:hi].sum())
        assert len(a) == blooms[max(H, lo):hi].sum()
        neg = [e for e in a if not e['count']]
        row.update(scored=len(a), none=len(neg), false_claim=sum(e['claim'] for e in neg),
                   raw_false_claim=sum(e['pick']>=0 for e in neg), multiple=sum(e['count']>1 for e in a))
        for key_name, prefix in [('count',''), ('long','long_'), ('only_long','only_long_')]:
            pos = [e for e in a if e[key_name]]
            row[prefix+'positive'] = len(pos)
            for name, choice in [('hit','pick'), ('flower_hit','flower'), ('sow_hit','sow'),
                                 ('threshold_hit','pick')]:
                hits = sum(e['hit' if choice == 'pick' else name]
                           and (name != 'threshold_hit' or e['claim'])
                           and (not prefix or e[choice] >= 4) for e in pos)
                row[prefix+name] = hits
                row[prefix+name+'_rate'] = hits / len(pos) if pos else ''
        yield row


def main():
    summary, detail = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for label, seeds in GROUPS.items():
            jobs = [(s, a) for s in seeds for a in CFG['arms']]
            results = list(pool.map(replay, jobs))
            summary.extend(summarize(label, results))
            detail.extend(e for *_, part in results for e in part)
            print(label, summary[-1]['blooms'], flush=True)
    write_csv(OUT / 'bed.csv', summary)
    write_csv(OUT / 'bed_events.csv', detail)


if __name__ == '__main__':
    main()
