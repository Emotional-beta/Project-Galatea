"""Re-score the fixed table's two observed turns under reduced training histories."""
from collections import defaultdict
from fractions import Fraction

from visits import OUT, event, read, stream, write
from evidence03 import uncertainty
from invariance import GroupModel
import numpy as np

SOURCE = OUT / 'symmetry' / 'fixed'
BASE = OUT / 'symmetry' / 'shortcut'
METHODS = ('raw_group', 'raw_shortcut', 'balanced_group', 'balanced_shortcut', 'missing_group')


def by_key(name):
    data = defaultdict(list)
    for row in read(SOURCE / name):
        data[int(row['key'])].append(row)
    return data


def balance(book, pair, rng):
    strata = defaultdict(lambda: [[], []])
    for i, e in enumerate(book):
        distance = sum(a != b for a, b in zip(e.sight[2:4], pair))
        assert distance in (1, 2)
        strata[e.sight.texture, e.move.turn][distance-1].append(i)
    indices = []
    for buckets in strata.values():
        n = min(map(len, buckets))
        for bucket in buckets:
            indices.extend(rng.choice(bucket, n, replace=False))
    return [book[i] for i in sorted(indices)]


def shortcut(book, name, summary):
    rates = []
    for t in (0, 1):
        lights = [e.feel.light for e in book if e.move.turn == t]
        summary[f'{name}_n{t}'] = len(lights)
        summary[f'{name}_lights{t}'] = sum(lights)
        if lights:
            rates.append(Fraction(sum(lights), len(lights)))
    if len(rates) < 2:
        return None
    return 'tie' if rates[0] == rates[1] else int(rates[1] < rates[0])


def fit(book):
    if not book:
        return None
    return GroupModel([e.sight[2:] + (e.move.turn,) for e in book],
                      [e.feel.light for e in book], 2)


def evaluate(key, training, cards):
    book = [event(r) for r in training]
    pair, = {(int(r['first']), int(r['second'])) for r in cards}
    balanced = balance(book, pair, stream(119, key))
    missing = [e for e in book if e.sight.first != pair[0]]
    complete = len({e.sight.second for e in missing}) == 2
    summary = dict(key=key, first=pair[0], second=pair[1], cards=len(cards),
                   raw_n=len(book), balanced_n=len(balanced), missing_n=len(missing))
    directions = {'raw_shortcut': shortcut(book, 'raw', summary),
                  'balanced_shortcut': shortcut(balanced, 'balanced', summary)}
    models = {'balanced_group': fit(balanced), 'missing_group': fit(missing) if complete else None}
    for name, turn in directions.items():
        summary[name+'_direction'] = turn
    for name, model in models.items():
        summary[name+'_map'] = ' '.join(map(str, model.best)) if model else None

    rows = []
    for card in cards:
        turn = int(card['turn'])
        texture = int(card['texture'])
        lamps = [int(card[f'lamp{t}']) for t in (0, 1)]
        row = dict(key=key, card=int(card['card']), texture=texture, turn=turn,
                   lamp0=lamps[0], lamp1=lamps[1], random_success=lamps[turn],
                   possible_success=max(lamps))
        choices = {'raw_group': (int(card['group_turn']), int(float(card['group_p']) > .5))}
        for name, direction in directions.items():
            chosen = turn if direction == 'tie' else direction
            choices[name] = (chosen, int(chosen == turn))
        for name, model in models.items():
            p = [model.dist((*pair, texture, t))[1] for t in (0, 1)] if model else None
            row[name+'_p0'] = p[0] if p else None
            row[name+'_p1'] = p[1] if p else None
            if p:
                chosen = turn if abs(p[0]-p[1]) <= 1e-12 else int(p[1] > p[0])
                choices[name] = (chosen, int(p[turn] > .5))
        for name in METHODS:
            chosen, prediction = choices.get(name, (None, None))
            row[name+'_turn'] = chosen
            row[name+'_correct'] = int(prediction == lamps[turn]) if chosen is not None else None
            row[name+'_success'] = lamps[chosen] if chosen is not None else None
        for metric in ('correct', 'success'):
            assert row['raw_group_'+metric] == int(card['group_'+metric])
        rows.append(row)
    for field in ('lamp0', 'lamp1', 'random_success', 'possible_success'):
        summary[field] = sum(r[field] for r in rows)
    for name in METHODS:
        valid = all(r[name+'_turn'] is not None for r in rows)
        summary[name+'_valid'] = int(valid)
        for metric in ('correct', 'success'):
            field = name+'_'+metric
            summary[field] = sum(r[field] for r in rows) if valid else None
    return summary, rows


def contrasts(learners):
    for left, right in [('raw_group', 'raw_shortcut'), ('balanced_group', 'balanced_shortcut'),
                        ('raw_group', 'balanced_group'), ('raw_shortcut', 'balanced_shortcut'),
                        ('raw_group', 'missing_group'), ('missing_group', 'random')]:
        for metric in (('success',) if right == 'random' else ('correct', 'success')):
            a, b = left+'_'+metric, right+'_'+metric
            diff = np.array([(r[a]-r[b])/r['cards'] for r in learners
                             if r[a] is not None and r[b] is not None])
            stats = uncertainty(diff) if len(diff) else dict.fromkeys(
                ('difference', 'lo', 'hi', 'better', 'worse'))
            yield dict(metric=metric, comparison=left+'-'+right, **{**stats, 'n': len(diff)})


def main():
    training, cards = by_key('training.csv'), by_key('cards.csv')
    assert set(training) == set(cards) == set(range(6000, 6064))
    learners, trials = [], []
    for key in sorted(training):
        assert len(training[key]) == 160 and len(cards[key]) == 16
        learner, rows = evaluate(key, training[key], cards[key])
        learners.append(learner)
        trials.extend(rows)
    write(BASE/'learners.csv', learners)
    write(BASE/'cards.csv', trials)
    write(BASE/'contrasts.csv', list(contrasts(learners)))
    totals = dict(learners=len(learners), cards=len(trials))
    for field in ('raw_n', 'balanced_n', 'missing_n', 'lamp0', 'lamp1',
                  'random_success', 'possible_success'):
        totals[field] = sum(r[field] for r in learners)
    for name in METHODS:
        valid = [r for r in learners if r[name+'_valid']]
        totals[name+'_learners'] = len(valid)
        totals[name+'_cards'] = sum(r['cards'] for r in valid)
        for metric in ('correct', 'success'):
            field = name+'_'+metric
            totals[field] = sum(r[field] for r in valid)
    report = ''.join(f'{k}={v}\n' for k, v in totals.items())
    (BASE/'report.txt').write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
