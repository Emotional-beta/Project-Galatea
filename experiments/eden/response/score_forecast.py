"""Score 003-B common live questions. Run python -B score_forecast.py initial|all.

forecasts/{name} stores visible test slots (row, absolute tick, target, censor),
and equal_live_prob etc. in forecast.MODELS order. The matching prefix plus
weights, offsets, keys, counts identifies each frozen predictor.

network/{name} learns through the last observed live outcome. The final
question has no label and contributes no update. Keep the last two views and
actions so the pending question can be reconstructed on continuous resumption.
When resuming after a gap discard the pending question and start a new context.
"""
import argparse
import csv

from motion import (np, A, ARMS, GROUPS, CFG, EXAMPLE, SPLIT, STEPS, OUT,
                    token, save, csvout)
from forecast import evaluate, MODELS

HISTORIES = ('live', 'replay')
TRAINING = ('equal', 'full')
SUBSETS = ('all', 'still', 'changed', 'moved', 'gone')
METRICS = (['always_still'] + [f'{h}_{m}' for h in HISTORIES for m in MODELS]
           + ['gain_live', 'gain_replay', 'gain_diff'])
FREQUENCIES = ('asked', 'episodes', 'interrupted', 'censored', 'all', 'still', 'moved', 'gone',
               'limit', 'live_available', 'replay_available')


def read(mode, name):
    with np.load(OUT/'raw'/mode/name, allow_pickle=False) as z:
        return {k: z[k] for k in ('ids', 'begin', 'mate', 'a', 'view', 'act')}


def network(live):
    end = live['act'].shape[1]
    log, state = evaluate(live['view'], live['act'], split=end)
    return dict(**state, ids=live['ids'], learned=log['learned'], tick=live['begin']+end,
                pending=log['censored'][:, -1], tail_view=live['view'][:, -2:],
                tail_act=live['act'][:, -2:])


def compare(live, replay, split=SPLIT):
    for key in ('ids', 'begin', 'mate', 'a'):
        np.testing.assert_array_equal(live[key], replay[key])
    assert live['act'].shape == replay['act'].shape
    assert 1 <= split < live['act'].shape[1]
    out = dict(ids=live['ids'], models=np.array(MODELS), split=split, begin=live['begin'])
    streams = {'live': live, 'replay': replay}
    # A label is available when the observer remains awake in a window.
    for h, z in streams.items():
        answered = (z['view'][:, :split-1, 2] >= 0) & (z['view'][:, 1:split, 1] >= 0)
        out[h+'_available'] = answered.sum(1)
    out['limit'] = np.minimum(out['live_available'], out['replay_available'])
    seen = live['view'][:, split:, 2] >= 0
    row, t = np.nonzero(seen)
    starts = seen.copy()
    starts[:, 1:] &= ~seen[:, :-1]
    out.update(row=row.astype('i4'), tick=(live['begin']+split+t).astype('i4'),
               episodes=starts.sum(1))
    # Warm up only the context with the last live training slot. No update
    # crosses the split, even when the training history comes from replay.
    for training in TRAINING:
        for h, z in streams.items():
            prefix = f'{training}_{h}_'
            limit = out['limit'] if training == 'equal' else out[h+'_available']
            train, state = evaluate(z['view'][:, :split], z['act'][:, :split], split,
                                    learn_limit=limit)
            np.testing.assert_array_equal(train['learned'], limit)
            del train
            out.update({prefix+k: v for k, v in state.items()})
            test, _ = evaluate(live['view'][:, split-1:], live['act'][:, split-1:], 0, state)
            assert not test['learned'].any()
            out[prefix+'prob'] = test['prob'][row, t+1]
            answer = test['target'][row, t+1]
            if 'target' not in out:
                out.update(target=answer, censored=test['censored'][row, t+1])
            else:
                np.testing.assert_array_equal(out['target'], answer)
            del test
    return out


def pair_scores(data, live):
    """Sum directional scores into the birth pair before any resampling."""
    a = np.flatnonzero(live['a'])
    b = live['mate'][a]
    assert np.array_equal(np.sort(np.r_[a, b]), np.arange(len(data['ids'])))
    pair = np.empty(len(data['ids']), int)
    pair[a] = pair[b] = np.arange(len(a))
    row, y = data['row'], data['target']
    valid = y >= 0
    masks = (valid, y == 0, y > 0, (y > 0) & (y < 6), y == 6)
    def count(mask):
        return np.bincount(pair[row[mask]], minlength=len(a))
    counts = {k: count(mask) for k, mask in zip(SUBSETS, masks)}
    counts.update(asked=count(y != -1), interrupted=count((y == -2) & ~data['censored']),
                  censored=count(data['censored']))
    for key in ('episodes', 'limit', 'live_available', 'replay_available'):
        counts[key] = data[key][a] + data[key][b]
    assert np.array_equal(counts['asked'], counts['all']+counts['interrupted']+counts['censored'])
    labels = np.eye(7)[y[valid]]
    sums = np.zeros((len(a), len(TRAINING), len(SUBSETS), len(METRICS)))
    for i, training in enumerate(TRAINING):
        scores = []
        for h in HISTORIES:
            p = data[f'{training}_{h}_prob'][valid]
            scores.append(((p-labels[:, None, :])**2).sum(-1))
        gains = [s[:, 1]-s[:, 2] for s in scores]
        loss = np.column_stack([2*(y[valid] != 0), *scores, *gains, gains[0]-gains[1]])
        for j, mask in enumerate(masks):
            np.add.at(sums[:, i, j], pair[row[mask]], loss[mask[valid]])
    return a, b, counts, sums


def collect(seed, arm, prior):
    name = token(seed, arm)
    live = read('live', name)
    assert live['act'].shape[1] == STEPS
    save(OUT/'network'/name, **network(live))
    if seed == EXAMPLE:
        return []
    data = compare(live, read('replay', name))
    save(OUT/'forecasts'/name, **data)
    a, b, counts, sums = pair_scores(data, live)
    rows = []
    for i, (u, v) in enumerate(zip(a, b)):
        left, right = map(int, live['ids'][[u, v]])
        seen = prior[seed, arm, left, right]
        info = dict(seed=seed, arm=arm, a=left, b=right, seen_A=seen,
                    **{k: int(x[i]) for k, x in counts.items()})
        rows.append((info, sums[i]))
    print('forecast', name, int(counts['all'].sum()), flush=True)
    return rows


def pair_rows(rows):
    for info, sums in rows:
        for i, training in enumerate(TRAINING):
            for j, subset in enumerate(SUBSETS):
                yield dict(seed=info['seed'], arm=info['arm'], a=info['a'], b=info['b'],
                           training=training, subset=subset, n=info[subset],
                           **dict(zip((m+'_sum' for m in METRICS), sums[i, j])))


def bootstrap(blocks, draws):
    """Rows are birth pairs. Use the same multiplicity for every score and count."""
    rng = np.random.default_rng(CFG['seed'])
    total = np.zeros((draws+1, blocks[0].shape[1]))
    for block in blocks:
        total[0] += block.sum(0)
        n = len(block)
        for start in range(1, draws+1, 500):
            part = total[start:start+500]
            weights = rng.multinomial(n, np.full(n, 1/n), size=len(part))
            part += weights @ block
    return total


def frequencies(total, group, arm, prior):
    fields = dict(zip(FREQUENCIES, total.T))
    row = dict(group=group, arm=arm, prior=prior,
               **{key: int(col[0]) for key, col in fields.items()})
    for key, base in [('interrupted', 'asked'), ('still', 'all'), ('moved', 'all'), ('gone', 'all')]:
        ok = fields[base] > 0
        ratio = fields[key][ok] / fields[base][ok]
        row[key+'_rate'] = ratio[0] if len(ratio) else ''
        row[key+'_lower'], row[key+'_upper'] = (
            np.percentile(ratio[1:], [2.5, 97.5]) if len(ratio) > 1 else ('', ''))
    return row


def summarize(rows, groups, frequency_rows, draws=CFG['bootstrap']):
    by_seed = {}
    for info, sums in rows:
        pair = (info['a'], info['b'])
        arms = by_seed.setdefault(info['seed'], {}).setdefault(pair, {})
        assert info['arm'] not in arms
        arms[info['arm']] = (info, sums)
    for group, seeds in groups.items():
        for arm in [*ARMS, 'all']:
            for prior in (('any', 'seen', 'unseen') if arm == 'all' else ('any',)):
                blocks = []
                for seed in seeds:
                    block = []
                    for _, arms in sorted(by_seed[seed].items()):
                        assert set(arms) == set(ARMS)
                        values = np.zeros((len(TRAINING), len(SUBSETS), 1+len(METRICS)))
                        freq = np.zeros(len(FREQUENCIES))
                        for key in (ARMS if arm == 'all' else [arm]):
                            info, sums = arms[key]
                            if prior != 'any' and bool(info['seen_A']) != (prior == 'seen'):
                                continue
                            values[:, :, 0] += [info[k] for k in SUBSETS]
                            values[:, :, 1:] += sums
                            freq += [info[k] for k in FREQUENCIES]
                        block.append(np.r_[freq, values.ravel()])
                    blocks.append(np.array(block))
                totals = bootstrap(blocks, draws)
                frequency_rows.append(frequencies(totals[:, :len(FREQUENCIES)], group, arm, prior))
                total = totals[:, len(FREQUENCIES):].reshape(draws+1, *values.shape)
                for i, training in enumerate(TRAINING):
                    for j, subset in enumerate(SUBSETS):
                        part = total[:, i, j]
                        ok = part[:, 0] > 0
                        if not ok[0]:
                            continue
                        rates = part[ok, 1:]/part[ok, :1]
                        lo, hi = (np.percentile(rates[1:], [2.5, 97.5], axis=0) if len(rates) > 1
                                  else np.full((2, len(METRICS)), np.nan))
                        for m, metric in enumerate(METRICS):
                            yield dict(group=group, arm=arm, prior=prior, training=training,
                                       subset=subset, metric=metric, n=int(part[0, 0]),
                                       mean=rates[0, m], lower=lo[m], upper=hi[m],
                                       valid_draws=len(rates)-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial', 'all'])
    stage = parser.parse_args().stage
    with (A/'pairs-all.csv').open(encoding='utf-8-sig') as stream:
        prior = {(int(r['seed']), r['arm'], int(r['a']), int(r['b'])): int(int(r['mutual_ticks']) > 0)
                 for r in csv.DictReader(stream)}
    rows = []
    for seed in GROUPS[stage]+[EXAMPLE]:
        for arm in ARMS:
            rows.extend(collect(seed, arm, prior))
    groups = GROUPS if stage == 'all' else {stage: GROUPS[stage]}
    csvout(OUT/f'forecast-counts-{stage}.csv', (info for info, _ in rows))
    csvout(OUT/f'forecast-pairs-{stage}.csv', pair_rows(rows))
    frequency_rows = []
    csvout(OUT/f'forecast-summary-{stage}.csv', summarize(rows, groups, frequency_rows))
    csvout(OUT/f'forecast-frequency-{stage}.csv', frequency_rows)


if __name__ == '__main__':
    main()
