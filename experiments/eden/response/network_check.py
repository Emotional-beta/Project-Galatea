"""Post-hoc 003-B additive softmax ablation on shared live questions."""
import argparse

from motion import np, OUT, SPLIT, ARMS, GROUPS, CFG, token, csvout
from forecast import FEATURES, RATE, _motion
from score_forecast import bootstrap, read, HISTORIES
from numba import njit

MODELS = ('motion', 'action', 'position', 'full')
SUBSETS = ('all', 'both_moved')
GAINS = (('action', 0, 1), ('position', 0, 2), ('full', 0, 3),
         ('action_given_position', 2, 3), ('position_given_action', 1, 3))
METRICS = ([h+'_'+m for h in HISTORIES for m in MODELS]
           + ['gain_'+k+'_'+h for k, _, _ in GAINS for h in (*HISTORIES, 'diff')])


@njit
def _fit(view, act, split, limit, test_view, test_act, rows, times):
    # Compute only answered training items. The preceding tick is still
    # available even if it did not produce a scored item.
    out = np.zeros((len(rows), 4, 7), np.float32)
    question = 0
    features = np.empty(5, np.int32)
    prob = np.empty(7, np.float32)
    for i in range(len(view)):
        weights = np.zeros((4, FEATURES, 7))
        learned = 0
        for phase in range(2):
            if phase == 0:
                frames, acts = view[i], act[i]
            else:
                frames, acts = test_view[i], test_act[i]
            if question < len(rows) and rows[question] < i:
                raise ValueError('Questions out of order')
            for t in range(0 if phase == 0 else split, len(frames)):
                if phase == 0:
                    if t+1 >= split or learned == limit[i]:
                        break
                    if frames[t, 2] < 0 or frames[t+1, 1] < 0:
                        continue
                    y = 6 if frames[t+1, 2] != frames[t, 2] else _motion(frames[t], frames[t+1])
                    learned += 1
                else:
                    if question == len(rows) or rows[question] != i:
                        break
                    if t != times[question]:
                        continue
                x, z, mark, dx, dz = frames[t]
                last = 6
                if t and frames[t-1, 2] == mark:
                    last = _motion(frames[t-1], frames[t])
                prev = 20 if not t or acts[t-1] == 13 else int(acts[t-1])
                features[:] = (0, 2+3*(dz-z-1)+dx+x, 10+last, 17+prev, 39+3*z+x)
                for m in range(4):
                    logits = np.zeros(7)
                    for k in range(5):
                        if k < 3 or (m & (1 << (k-3))):
                            logits += weights[m, features[k]]
                    scores = np.exp(logits-logits.max())
                    prob[:] = scores/scores.sum()
                    if phase == 0:
                        for k in range(5):
                            if k < 3 or (m & (1 << (k-3))):
                                for j in range(7):
                                    weights[m, features[k], j] += RATE*(int(y == j)-prob[j])
                    else:
                        out[question, m] = prob
                if phase:
                    question += 1
        assert learned == limit[i]
    assert question == len(rows)
    return out


def compare(live, replay, data):
    for key in ('ids', 'begin', 'a', 'mate'):
        np.testing.assert_array_equal(live[key], replay[key])
    for key in ('ids', 'begin'):
        np.testing.assert_array_equal(data[key], live[key])
    split = int(data['split'])
    r, t = np.nonzero(live['view'][:, split:, 2] >= 0)
    t += split
    np.testing.assert_array_equal(r, data['row'])
    np.testing.assert_array_equal(t+live['begin'], data['tick'])
    streams = (live, replay)
    budgets = [((s['view'][:, :split-1, 2] >= 0) & (s['view'][:, 1:split, 1] >= 0)).sum(1)
               for s in streams]
    limit = np.minimum(*budgets)
    np.testing.assert_array_equal(limit, data['limit'])
    y = data['target']
    keep = y >= 0
    truth = np.eye(7)[y[keep]]
    losses = []
    for h, stream in zip(HISTORIES, streams):
        pred = _fit(stream['view'], stream['act'], split, limit, live['view'], live['act'], r, t)
        np.testing.assert_array_equal(pred[:, 3], data['equal_'+h+'_prob'][:, 4])
        losses.append(((pred[keep]-truth[:, None])**2).sum(2))
    columns = [*losses]
    for _, base, added in GAINS:
        a, b = (loss[:, base]-loss[:, added] for loss in losses)
        columns.extend([a, b, a-b])
    values = np.column_stack(columns)
    a = np.flatnonzero(live['a'])
    b = live['mate'][a]
    np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(len(limit)))
    pair = np.empty(len(limit), dtype=int)
    pair[a] = pair[b] = np.arange(len(a))
    both = (live['act'][r, t-1] < 4) & (y > 0) & (y < 6)
    totals = np.zeros((len(a), len(SUBSETS), 1+len(METRICS)))
    for j, mask in enumerate((keep, both)):
        np.add.at(totals[:, j, 0], pair[r[mask]], 1)
        np.add.at(totals[:, j, 1:], pair[r[mask]], values[mask[keep]])
    return a, b, totals


def summary(blocks, group, draws=CFG['bootstrap']):
    stats = bootstrap([b.reshape(len(b), -1) for b in blocks], draws)
    stats = stats.reshape(draws+1, len(SUBSETS), -1)
    for subset, sums in zip(SUBSETS, stats.transpose(1, 0, 2)):
        valid = sums[:, 0] > 0
        if not valid[0]:
            continue
        ratios = sums[valid, 1:]/sums[valid, :1]
        for i, key in enumerate(METRICS):
            lo, hi = np.percentile(ratios[1:, i], [2.5, 97.5]) if len(ratios)>1 else ('','')
            yield dict(group=group, subset=subset, metric=key, pairs=sum(map(len, blocks)),
                       n=int(sums[0, 0]), mean=ratios[0, i], lower=lo, upper=hi,
                       valid_draws=len(ratios)-1)


def main(stage):
    blocks, rows = {}, []
    for seed in GROUPS[stage]:
        paired = {}
        for arm in ARMS:
            name = token(seed, arm)
            live = read('live', name)
            with np.load(OUT/'forecasts'/name) as data:
                assert int(data['split']) == SPLIT
                a, b, totals = compare(live, read('replay', name), data)
            for i, j, sums in zip(a, b, totals):
                key = tuple(map(int, live['ids'][[i,j]]))
                by_arm = paired.setdefault(key, {})
                assert arm not in by_arm
                by_arm[arm] = sums
                for subset, values in zip(SUBSETS, sums):
                    rows.append(dict(seed=seed, arm=arm, a=key[0], b=key[1], subset=subset,
                                     n=int(values[0]), **dict(zip([k+'_sum' for k in METRICS], values[1:]))))
        blocks[seed] = np.array([sum(paired[key][arm] for arm in ARMS) for key in sorted(paired)])
    groups = GROUPS if stage == 'all' else {stage: GROUPS[stage]}
    csvout(OUT/f'network-pairs-{stage}.csv', rows)
    csvout(OUT/f'network-check-{stage}.csv',
           (row for group, seeds in groups.items() for row in summary([blocks[s] for s in seeds], group)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial', 'all'])
    main(parser.parse_args().stage)
