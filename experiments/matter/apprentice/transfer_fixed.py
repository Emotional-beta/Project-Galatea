"""Hold one stock pair out of free play, then compare predictions and turn choices."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from visits import OUT, marks, new_trial, observe, run, stream, write
from mind import Model, draw_move
from evidence03 import uncertainty
from invariance import GroupModel
import numpy as np

BASE = OUT / 'symmetry' / 'fixed'
KEYS = range(6000, 6064)
COUNT = 160
METHODS = ('group', 'plain', 'broken')


def held_pair(key):
    return divmod(int(stream(114, key).integers(4)), 2)


def practice(key):
    held = held_pair(key)
    book, rows = [], []
    index = 0
    while len(book) < COUNT:
        # Mirror only the stock draw in new_trial. Rejected pieces never reach play.
        supply = stream(11, key, index, 0)
        supply.choice((3, 5, 7, 9))
        if tuple(supply.integers(2, size=2)) != held:
            memory, row = new_trial(key, index, book)
            assert (row['a'], row['b']) != held and row['residual'] == 0
            book.append(memory)
            rows.append(row)
        index += 1
    return book, rows


def fit(book, key):
    x = [e.sight[2:] + (e.move.turn,) for e in book]
    feels = [e.feel for e in book]
    broken = feels.copy()
    strata = defaultdict(list)
    for i, row in enumerate(x):
        strata[row[2:]].append(i)
    rng = stream(115, key)
    for indices in strata.values():
        for i, j in zip(indices, rng.permutation(indices)):
            broken[i] = feels[j]

    def sensors(data):
        return (GroupModel(x, [f.light for f in data], 2),
                GroupModel(x, [f.hand for f in data], 4))

    return Model(book), dict(group=sensors(feels), broken=sensors(broken))


def forecast(sight, move, plain, models):
    moves = [move._replace(turn=t) for t in (0, 1)]
    joint = plain.predict(sight, moves)
    estimates = {'plain': (joint[:, 1].sum(axis=1), joint[move.turn].sum(axis=0) @ np.arange(4))}
    for name, (lamp, hand) in models.items():
        x = [sight[2:] + (m.turn,) for m in moves]
        estimates[name] = ([lamp.dist(v)[1] for v in x], hand.dist(x[move.turn]) @ np.arange(4))
    out = {}
    for name, (p, mean) in estimates.items():
        turn = move.turn if abs(p[0]-p[1]) <= 1e-12 else int(p[1] > p[0])
        out.update({name+'_p0': p[0], name+'_p1': p[1], name+'_p': p[move.turn],
                    name+'_hand': mean, name+'_turn': turn})
    return out


def stock():
    for n, first, cuts in [(12, 'rows', (3, 5, 7, 9)), (16, 'shift', (4, 6, 10, 12))]:
        for grain in (first, 'band'):
            for cut in cuts:
                yield n, grain, cut


def tests(key, pair, plain, models):
    a, b = pair
    for j, (n, grain, cut) in enumerate(stock()):
        sight = observe(n, cut, a, b, grain, key)
        move = draw_move(sight, stream(116, key, j))
        seed = int(stream(117, key, j).integers(1, 2**31))
        row = dict(key=key, card=j, a=a, b=b, grain=grain, seed=seed,
                   **marks(sight), **move._asdict(), **forecast(sight, move, plain, models))
        results = [run(n, cut, a, b, move._replace(turn=t), seed, grain=grain) for t in (0, 1)]
        for t, response in enumerate(results):
            assert response.residual == 0
            row[f'lamp{t}'] = response.lamp
            row[f'hand{t}'] = response.touch
            row[f'turn{t}_residual'] = response.residual
        initial = results[move.turn]
        row.update(random_success=initial.lamp, hand=initial.touch,
                   possible_success=max(r.lamp for r in results))
        for name in METHODS:
            row[name+'_correct'] = int((row[name+'_p'] > .5) == initial.lamp)
            row[name+'_error'] = abs(row[name+'_hand']-initial.touch)
            row[name+'_success'] = results[row[name+'_turn']].lamp
        yield row


def totals(cards):
    counts = dict(cards=len(cards))
    for field in ('random_success', 'possible_success'):
        counts[field] = sum(r[field] for r in cards)
    for name in METHODS:
        for metric in ('correct', 'success'):
            field = name+'_'+metric
            counts[field] = sum(r[field] for r in cards)
        counts[name+'_mae'] = np.mean([r[name+'_error'] for r in cards])
    return counts


def evaluate(key):
    pair = held_pair(key)
    book, training = practice(key)
    plain, models = fit(book, key)
    cards = list(tests(key, pair, plain, models))
    assert len(cards) == 16 and all(e.sight[2:4] != (cards[0]['first'], cards[0]['second'])
                                    for e in book)
    learner = dict(key=key, a=pair[0], b=pair[1], visits=len(book), **totals(cards))
    for name, sensors in models.items():
        for sense, model in zip(('lamp', 'hand'), sensors):
            label = name+'_'+sense
            learner[label+'_map'] = ' '.join(map(str, model.best))
            learner[label+'_mass'] = model.best_mass
    return training, cards, learner


def contrasts(learners):
    for comparator in ('plain', 'broken'):
        for metric in ('correct', 'success', 'mae'):
            def score(r, name):
                return r[name+'_'+metric] / (1 if metric == 'mae' else r['cards'])
            left, right = ('group', comparator) if metric != 'mae' else (comparator, 'group')
            delta = np.array([score(r, left)-score(r, right) for r in learners])
            yield dict(metric=metric, comparison=left+'-'+right, **uncertainty(delta))


def main():
    parser = ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    training, cards, learners = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for visits, tests_for_key, learner in pool.map(evaluate, KEYS):
            training.extend(visits)
            cards.extend(tests_for_key)
            learners.append(learner)
    residual = sum(r['residual'] for r in training) + sum(
        r['turn0_residual'] + r['turn1_residual'] for r in cards)
    assert residual == 0
    write(BASE/'training.csv', training)
    write(BASE/'cards.csv', cards)
    write(BASE/'learners.csv', learners)
    write(BASE/'contrasts.csv', list(contrasts(learners)))
    summary = dict(learners=len(learners), visits=len(training), **totals(cards),
                   test_runs=2*len(cards), residual=residual)
    report = ''.join(f'{k}={v}\n' for k, v in summary.items())
    (BASE/'report.txt').write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
