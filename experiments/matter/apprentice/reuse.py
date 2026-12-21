"""Rank translated actions from the frozen play books on the original exam."""
from time import perf_counter

from visits import marks, observe, run, stream, write
from practice import BASE, COUNT, KEYS
from exam import USES, cards, get_books
from mind import Model, Move, choose, replay, signature, translate
from evidence03 import avg, diff_by_history, group, print_diff, rows, select, uncertainty


def propose(book, model, sight, key, card):
    actions = [translate(e, sight) for e in book]
    strict = [j for j, e in enumerate(book)
              if signature(sight, actions[j]) == signature(e.sight, e.move)]
    assert strict
    pred = model.predict(sight, actions)
    proposals = []
    for i, (use, want) in enumerate(USES.items()):
        matches = [j for j, e in enumerate(book)
                   if e.sight[2:] == sight[2:] and want[e.feel]]
        copy = replay(book, sight, want, stream(24, key, card, i))
        best = matches[choose(pred[matches], want)] if matches else None
        exact = strict[choose(pred[strict], want)]
        for method, index in [('matched', best), ('all_old', choose(pred, want)),
                              ('strict_old', exact)]:
            action = copy if index is None else actions[index]
            expected = None if index is None else float(pred[index][want].sum())
            proposals.append((use, method, action, index, expected, len(matches), copy))
    return proposals


def examine(key, book):
    assert len(book) == COUNT
    model = Model(book)
    for card in cards(key):
        n, cut, a, b, grain = (card[k] for k in ('n', 'cut', 'a', 'b', 'grain'))
        sight = observe(n, cut, a, b, grain, key)
        proposals = propose(book, model, sight, key, card['card'])
        tested = {}
        for use, method, action, index, expected, count, copy in proposals:
            if action not in tested:
                tested[action] = run(n, cut, a, b, action, card['seed'], grain=grain)
            out = tested[action]
            assert out.residual == 0
            yield dict(subject=key, key=key, **card, **marks(sight), use=use,
                       method=method, **action._asdict(), source_i=index,
                       matching=count, fallback=int(index is None), expected=expected,
                       lamp=out.lamp, touch=out.touch, k=out.k, links=out.links,
                       hit=int(USES[use][out.lamp, out.touch]), residual=out.residual), copy


def summarize(data):
    lines = ['Paired differences in hit rate, percentile 95% CI, 5000 whole-key '
             'bootstrap samples over 64 keys. Empty matched pools use copy. '
             'strict_old excludes any translated move needing clipping.']
    for stock in ('move', 'grow', 'shift', 'all'):
        view = data if stock == 'all' else select(data, stock=stock)
        for use in USES:
            methods = group(select(view, use=use), 'method')
            n = len(methods['memory'])
            assert n == len(KEYS) * dict(move=4, grow=4, shift=8, all=16)[stock]
            fallback = len(select(methods['matched'], fallback=1))
            rates = [f'{name}={sum(int(r["hit"]) for r in rs)}/{n} ({avg(rs,"hit"):.4f})'
                     for name, rs in methods.items()]
            lines.append(f'{stock} {use} ' + ', '.join(rates) + f', fallback={fallback}')
            if stock == 'shift':
                for left, right in [('memory', 'copy'), ('memory', 'matched'),
                                    ('memory', 'all_old'), ('matched', 'copy'),
                                    ('all_old', 'copy'), ('all_old', 'matched'),
                                    ('memory', 'strict_old'), ('strict_old', 'copy'),
                                    ('strict_old', 'all_old')]:
                    diff = diff_by_history(methods[left], methods[right], 'hit')
                    assert len(diff) == len(KEYS)
                    lines.append(print_diff(f'  {left}-{right}', uncertainty(diff)))
    return '\n'.join(lines) + '\n'


def main():
    start = perf_counter()
    books = get_books('play')
    tests = []
    for i, key in enumerate(KEYS, 1):
        tests.extend(examine(key, books[key]))
        if i == 1 or i % 8 == 0:
            print(i, len(KEYS), round(perf_counter()-start, 1), flush=True)

    # The original outcomes are opened only after every new choice has been tested.
    original = [r for r in rows(BASE/'choices.csv') if r['method'] in ('memory', 'copy')]
    copies = {(int(r['key']), int(r['card']), r['use']): r for r in select(original, method='copy')}
    assert len(original) == len(copies)*2 == len(KEYS)*16*len(USES)*2
    assert len(tests) == len(copies)*3
    for row, copy in tests:
        old = copies[row['key'], row['card'], row['use']]
        assert all(str(row[k]) == old[k] for k in ('stock','seed','grain','cut','n','a','b','matching'))
        assert copy == Move(*(int(old[k]) for k in Move._fields))
        if copy == Move(*(row[k] for k in Move._fields)):
            assert row['hit'] == int(old['hit'])
    write(BASE/'reuse.csv', [row for row, _ in tests])
    report = summarize(original + rows(BASE/'reuse.csv'))
    (BASE/'reuse.txt').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
