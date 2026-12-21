"""Matched texture trials and whole-colour-pair holdouts on frozen play histories."""
from collections import defaultdict
from time import perf_counter

from visits import observe, read, run, stream, write, marks
from exam import cards, get_books
from practice import BASE, COUNT, KEYS
from mind import Model, Move, Sight, draw_move
import numpy as np


def balanced(book, rng):
    strata = defaultdict(lambda: [[], []])
    for i, e in enumerate(book):
        s = e.sight
        strata[s.first, s.second, e.move.turn][s.texture].append(i)
    kept = []
    for groups in strata.values():
        n = min(map(len, groups))
        for group in groups:
            kept.extend(rng.choice(group, n, replace=False))
    return [book[i] for i in sorted(kept)]


def texture_trials(key, book):
    sample = balanced(book, stream(61, key))
    model = Model(sample)
    means = [np.mean([e.feel.hand for e in sample if e.sight.texture == t])
             for t in (0, 1)]
    assert sum(e.sight.texture for e in sample)*2 == len(sample) > 0
    for card in cards(key):
        j = card['card']
        args = [card[k] for k in ('n', 'cut', 'a', 'b')]
        grains = (card['grain'], 'band')
        sights = [observe(*args, grain, key) for grain in grains]
        move = draw_move(sights[0], stream(62, key, j))
        seed = int(stream(63, key, j).integers(1, 2**31))
        forecasts = {
            'model': [float(model.predict(s, move)[0].sum(axis=0) @ np.arange(4))
                      for s in sights],
            'mean': [float(means[s.texture]) for s in sights],
        }
        first, band = [run(*args, move, seed, grain=g) for g in grains]
        assert first.residual == band.residual == 0
        assert (first.lamp, first.links) == (band.lamp, band.links)
        order = int(np.sign(first.touch-band.touch))
        row = dict(key=key, kept=len(sample), **card, **marks(sights[0]), **move._asdict(),
                   lamp=first.lamp, first_touch=first.touch, band_touch=band.touch, order=order)
        row['seed'] = seed
        for name, (x, y) in forecasts.items():
            pred = int(np.sign(x-y)) if abs(x-y) > 1e-12 else 0
            row[name+'_first'] = x
            row[name+'_band'] = y
            row[name+'_order'] = pred
            row[name+'_mae'] = (abs(x-first.touch)+abs(y-band.touch))/2
        yield row


def random_control(book, pair, rng):
    # Match retained counts per visible texture and turn, ignoring both outcomes.
    strata = defaultdict(list)
    for i, e in enumerate(book):
        strata[e.sight.texture, e.move.turn].append(i)
    kept = []
    for group in strata.values():
        n = sum(book[i].sight[2:4] != pair for i in group)
        kept.extend(rng.choice(group, n, replace=False))
    return [book[i] for i in sorted(kept)]


def lamp_trials(key, book, rows):
    full = Model(book)
    held = {}
    for row in rows:
        j = int(row['card'])
        sight = Sight(*(int(row[k]) for k in Sight._fields))
        move = Move(*(int(row[k]) for k in Move._fields))
        pair = sight[2:4]
        if pair not in held:
            sample = [e for e in book if e.sight[2:4] != pair]
            held[pair] = len(sample), Model(sample)
        n, reduced = held[pair]
        control = random_control(book, pair, stream(64, key, j))
        assert len(control) == n < len(book)
        lamp = int(row['lamp'])
        result = dict(key=key, card=j, **marks(sight), **move._asdict(), lamp=lamp, kept=n)
        for name, model in [('full', full), ('held', reduced), ('random', Model(control))]:
            p = float(model.predict(sight, move)[0, 1].sum())
            result[name+'_p'] = p
            result[name+'_correct'] = int((p > .5) == lamp)
        assert abs(result['full_p']-float(row['p_light'])) < 1e-10
        assert result['full_correct'] == int(row['correct'])
        yield result


def summary(key, texture, lamp):
    assert len(texture) == len(lamp)
    counts = dict(key=key, cards=len(texture), balanced=np.mean([r['kept'] for r in texture]),
                  first_harder=sum(r['order']==1 for r in texture),
                  tied=sum(r['order']==0 for r in texture),
                  band_harder=sum(r['order']==-1 for r in texture))
    for name in ('model', 'mean'):
        for sign, label in [(1, 'first'), (0, 'tie'), (-1, 'band')]:
            counts[name+'_'+label] = sum(r[name+'_order']==sign for r in texture)
        counts[name+'_right_diff'] = sum(r['order']!=0 and r['order']==r[name+'_order']
                                         for r in texture)
        counts[name+'_right_tie'] = sum(r['order']==r[name+'_order']==0 for r in texture)
        counts[name+'_mae'] = np.mean([r[name+'_mae'] for r in texture])
    for name in ('full', 'held', 'random'):
        counts[name+'_correct'] = sum(r[name+'_correct'] for r in lamp)
    return counts


def main():
    start = perf_counter()
    books = get_books('play')
    tests = defaultdict(list)
    for r in read(BASE/'predictions.csv'):
        if int(r['age']) == COUNT:
            tests[int(r['key'])].append(r)
    assert set(books) == set(tests) == set(KEYS)
    texture, lamp, subjects = [], [], []
    for i, key in enumerate(KEYS, 1):
        assert len(books[key]) == COUNT
        assert sorted(int(r['card']) for r in tests[key]) == list(range(16))
        t = list(texture_trials(key, books[key]))
        l = list(lamp_trials(key, books[key], tests[key]))
        subjects.append(summary(key, t, l))
        texture.extend(t)
        lamp.extend(l)
        if i == 1 or i % 8 == 0:
            print(i, len(KEYS), round(perf_counter()-start, 1))
    write(BASE/'texture.csv', texture)
    write(BASE/'texture_lamp.csv', lamp)
    write(BASE/'texture_subjects.csv', subjects)
    total = summary('all', texture, lamp)
    lines = [f'{k}={v}' for k, v in total.items()]
    for metric, a, b in [('mae', 'mean', 'model'), ('correct', 'full', 'held'),
                         ('correct', 'random', 'held'), ('correct', 'full', 'random')]:
        diff = np.array([r[a+'_'+metric]-r[b+'_'+metric] for r in subjects])
        lines.append(f'{a}-{b} {metric} by subject (+/0/-) = '
                     f'{sum(diff>0)}/{sum(diff==0)}/{sum(diff<0)}')
    report = '\n'.join(lines)+'\n'
    (BASE/'texture.txt').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
