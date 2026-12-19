"""Post-hoc replay of recorded contacts with water delivery disconnected."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

from meadow import CFG, GROUPS, LENGTH, OUT, RAW, G, habitat, key, np, write_csv


def replay(job):
    seed, arm = job
    observations = []
    for half, name in enumerate(('early', 'keep')):
        with np.load(RAW / f'{name}-{key(seed, arm)}') as z:
            assert int(z['first']) == half * LENGTH
            if not half:
                ids = z['ids']
                n = len(ids)
                state = habitat.init(2*n)
                times = [[[], []] for _ in range(n*4)]
                previous = np.zeros((n, 4), bool)
            else:
                np.testing.assert_array_equal(z['ids'], ids)
            notes = z['note']
            saved = z['state']
            if seed == CFG['example']:
                pos = np.r_[z['start'][0], z['trace'][0, :, 0]].astype(int)
        for k in range(LENGTH):
            t = k + half * LENGTH
            sky = habitat.weather_at(t)
            before = state[:, :, 0] % 10 == 4
            habitat.advance(state, t, sky)
            rows = np.flatnonzero(notes[:, k, 3] >= 0)
            if len(rows):
                patch = notes[rows, k, 0]
                kind = notes[rows, k, 3]
                wheel = kind == 1
                target = rows[wheel] + n, patch[wheel], 0
                soil = state[target]
                effect = habitat.touch(state, np.r_[rows, rows+n], np.tile(patch, 2),
                                       np.tile(kind, 2), t, sky)
                state[target] = soil
                assert (effect[:len(rows)] == notes[rows, k, 4]).all()
            assert (state[:n] == saved[:, k]).all(), (seed, arm, t)
            assert (state[:n, :, 1:] == state[n:, :, 1:]).all()
            opened = (state[:, :, 0] % 10 == 4) & ~before
            archived = saved[:, k, :, 0] % 10 == 4
            assert (opened[:n] == (archived & ~previous)).all()
            previous = archived
            for row, garden in zip(*np.nonzero(opened)):
                times[(row % n)*4 + garden][row // n].append(t)
            if seed == CFG['example'] and t <= 1800:
                touched = notes[0, k, 0] == 3 and notes[0, k, 3] >= 0
                if touched or (k and saved[0, k, 3, 0] != saved[0, k-1, 3, 0]):
                    observations.append(dict(arm=arm, tick=t, x=G.X[pos[k]], y=G.Y[pos[k]],
                                             sky=sky, kind=notes[0,k,3] if touched else -1,
                                             change=notes[0,k,4] if touched else -1,
                                             original=state[0,3,0], disconnected=state[n,3,0]))
    return [(seed, int(i), arm, times[j*4:j*4+4]) for j, i in enumerate(ids)], observations


def summarize(group, records):
    people = defaultdict(list)
    for s, i, arm, gardens in records:
        people[s, i].append(gardens)
    assert all(len(v) == len(CFG['arms']) for v in people.values())
    n = len(people)
    rng = np.random.default_rng([CFG['seed'], records[0][0], 916])
    weights = rng.multinomial(n, np.full(n, 1/n), size=CFG['resamples']).astype(float)
    for phase, lo, hi in [('early', 0, LENGTH), ('keep', LENGTH, 2*LENGTH), ('both', 0, 2*LENGTH)]:
        pairs = [[[[[t for t in ts if lo <= t < hi] for ts in g]
                    for g in gardens] for gardens in paths] for paths in people.values()]
        counts = np.array([[[[len(a), len(b), a != b,
                             (a[0] if a else hi), (b[0] if b else hi)] for a,b in gardens]
                            for gardens in paths] for paths in pairs])
        for patch in [*range(4), 'all']:
            data = counts if patch == 'all' else counts[:,:,patch:patch+1]
            a, b, diff = data[:,:,:,:3].sum(axis=2).transpose(2,0,1)
            first_a, first_b = data[:,:,:,3:].min(axis=2).transpose(2,0,1)
            both = (first_a < hi) & (first_b < hi)
            changed = a != b
            any_garden = (data[:,:,:,0] != data[:,:,:,1]).any(2)
            values = np.column_stack(((a-b).mean(1), changed.mean(1), changed.any(1),
                                      any_garden.any(1), (diff>0).any(1)))
            row = dict(group=group, phase=phase, patch=patch, identities=n, paths=a.size,
                       original=a.sum(), disconnected=b.sum(), more=(a>b).sum(), fewer=(a<b).sum(),
                       changed_paths=changed.sum(), changed_ids=changed.any(1).sum(),
                       garden_changed_paths=any_garden.sum(), garden_changed_ids=any_garden.any(1).sum(),
                       timing_changed_paths=(diff>0).sum(), timing_changed_ids=(diff>0).any(1).sum(),
                       first_earlier=((first_a < first_b) & both).sum(),
                       first_later=((first_a > first_b) & both).sum(),
                       first_same=((first_a == first_b) & both).sum(),
                       original_only=((first_a < hi) & ~both).sum(),
                       disconnected_only=((first_b < hi) & ~both).sum())
            if n > 1:
                limits = np.quantile(weights @ values / n, [.025,.975], axis=0)
            for j, label in enumerate(('gain_per_path','path_rate','identity_rate','garden_rate','timing_rate')):
                row[label] = values[:,j].mean()
                row[label+'_low'] = limits[0,j] if n > 1 else ''
                row[label+'_high'] = limits[1,j] if n > 1 else ''
            yield row


def main():
    detail, summary, example = [], [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for group, seeds in GROUPS.items():
            jobs = [(s, arm) for s in seeds for arm in CFG['arms']]
            records = []
            for batch, observations in pool.map(replay, jobs):
                records.extend(batch)
                example.extend(observations)
            for s, i, arm, gardens in records:
                for patch, (a,b) in enumerate(gardens):
                    detail.append(dict(group=group, seed=s, id=i, arm=arm, patch=patch,
                                       original=len(a), disconnected=len(b),
                                       original_early=sum(t<LENGTH for t in a),
                                       disconnected_early=sum(t<LENGTH for t in b),
                                       original_keep=sum(t>=LENGTH for t in a),
                                       disconnected_keep=sum(t>=LENGTH for t in b),
                                       original_ticks=' '.join(map(str,a)),
                                       disconnected_ticks=' '.join(map(str,b))))
            summary.extend(summarize(group, records))
            print(group, len(records), flush=True)
    write_csv(OUT/'irrigation.csv', summary)
    write_csv(OUT/'irrigation_paths.csv', detail)
    write_csv(OUT/'irrigation609.csv', example)


if __name__ == '__main__':
    main()
