"""Fit small decision trees to a resident's successful visits and test on fresh pieces."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from visits import OUT, read, stream, write
from aims import make_plan, attempt
from effects import SENSES
from evidence03 import uncertainty
from freeplay import decode, LIMIT
from refinement import replay
from sequence import Command, View
from steady import lives, controlled, marks, LINKED
import numpy as np


ROOT = OUT / 'rules'
METHODS = ('hit', 'blind', 'clock', 'original', 'feedback')
FIELDS = ('turned', 'warm', 'light', 'hand')


def mode(moves):
    button = Counter(m.button for m in moves).most_common(1)[0][0]
    return Counter(m for m in moves if m.button == button).most_common(1)[0][0]


def impurity(examples):
    counts = Counter(m.button for _, m in examples)
    return len(examples) - sum(c * c for c in counts.values()) / len(examples)


def infer(episodes, fields=range(4)):
    """Only pre-action sensory readings and the action itself are used."""
    def split(rows):
        best, choice = impurity(rows), None
        for j in fields:
            for k in sorted({s[j] for s, _ in rows})[:-1]:
                low = [r for r in rows if r[0][j] <= k]
                high = [r for r in rows if r[0][j] > k]
                cost = impurity(low) + impurity(high)
                if cost < best - 1e-12:
                    choice, best = (j, k, low, high), cost
        if choice is None:
            return dict(move=mode([m for s, m in rows]), count=len(rows))
        j, k, low, high = choice
        return dict(field=FIELDS[j], threshold=k, low=split(low), high=split(high))

    examples = [(e.before[2:], e.move) for ep in episodes for e in ep]
    if not examples:
        raise ValueError('No demonstrations')
    return split(examples)


def act(tree, view):
    while 'field' in tree:
        tree = tree['low' if getattr(view, tree['field']) <= tree['threshold'] else 'high']
    return Command(*tree['move'])


def leaves(tree):
    return 1 if 'move' in tree else leaves(tree['low']) + leaves(tree['high'])


def clock(episodes):
    return [mode([ep[i].move for ep in episodes if i < len(ep)])
            for i in range(max(map(len, episodes)))]


def jobs():
    for source, history, winner in lives():
        branch = winner['branch']
        prior = read(OUT / 'aim' / 'coupled_lives' / branch / 'day450.csv')
        demos = [r for r in prior if r['hit'] == '1' and marks(r) == marks(source)]
        yield source, history, branch, demos
    prior = defaultdict(list)
    for r in read(LINKED / 'exam.csv'):
        if (r['label'], r['task'], r['hit']) == ('coupled', 'own', '1'):
            prior[r['key'], marks(r)].append(r)
    for source, history, _ in controlled():
        demos = sorted(prior[source['key'], marks(source)], key=lambda r: int(r['card']))
        yield source, history, '', demos


def evaluate(job):
    source, history, branch, demos = job
    assert source == demos[0]
    key = int(source['key'])
    first, second = pair = marks(source)
    a, b = int(source['a']), int(source['b'])
    episodes = list(map(decode, demos))
    plan = make_plan(key, list(map(decode, history)), pair, coupled=True)
    target = plan['target']
    assert all(ep[-1].after[3:] == target and ep[0].before[:2] == pair for ep in episodes)
    assert all(r['key'] == source['key'] for r in demos)
    tree, blind = infer(episodes), infer(episodes, range(3))
    ordered = clock(episodes)
    policies = dict(hit={}, blind={}, clock={}, feedback=plan['policies']['hit'])
    for sense in SENSES:
        v = View(*pair, *sense)
        for left in range(1, LIMIT + 1):
            policies['hit'][v, left] = act(tree, v)
            policies['blind'][v, left] = act(blind, v)
            policies['clock'][v, left] = ordered[min(len(ordered)-1, LIMIT-left)]
    plan = dict(pair=pair, target=target, policies=policies)
    original = tuple(e.move for e in episodes[0])
    if branch:
        n, cuts, grain = 12, (3, 5, 7, 9), 'rows'
    else:
        n, cuts, grain = 16, (4, 6, 10, 12), 'shift'
    meta = dict(branch=branch, key=key, first=first, second=second, n=n, a=a, b=b,
                grain=grain, target=''.join(map(str, target)), examples=len(episodes),
                leaves=leaves(tree), blind_leaves=leaves(blind))
    cards = []
    for rep, cut in enumerate(cuts * 16):
        seed = int(stream(110, key, first, second, rep).integers(1, 2**31))
        stock = n, cut, a, b, seed, grain
        path, info = attempt(key, plan, *stock)
        old, _ = replay(key, original, target, *stock)
        assert info['fallback'] == info['residual'] == 0
        info['original'] = int(any(e.after[3:] == target for e in old))
        cards.append(dict(meta, rep=rep, cut=cut, seed=seed, **info,
                          steps=json.dumps(path, separators=(',', ':'))))
    counts = {m: sum(c[m] for c in cards) for m in METHODS}
    row = dict(meta, tests=len(cards), **counts)
    return row, cards, dict(row, tree=tree, blind_tree=blind, clock_moves=ordered,
                            demo_ids=[int(r['i' if branch else 'card']) for r in demos],
                            examples_moves=[[e.move for e in ep] for ep in episodes])


def save(results, complete):
    people, batches, rules = zip(*results)
    write(ROOT / 'learner.csv', people)
    write(ROOT / 'cards.csv', [c for batch in batches for c in batch])
    (ROOT / 'rules.json').write_text(json.dumps(rules, indent=2), encoding='utf-8')
    if not complete:
        return
    controls = [p for p in people if not p['branch']]
    assert len({p['key'] for p in controls}) == len(controls) == 44
    assert len(people) == 54 and all(p['tests'] == 64 for p in people)
    contrasts = [dict(versus=m, **uncertainty(np.array([
        (p['hit']-p[m])/p['tests'] for p in controls]))) for m in METHODS[1:]]
    write(ROOT / 'contrasts.csv', contrasts)
    lines = ['Per learner 64 new pieces. hit = decision tree. blind = omit hand for action selection.',
             'clock = step index. original = first routine. feedback = prior full policy.']
    for selection in (controls, [p for p in people if p['branch']]):
        lines.extend([f'learners/pairs = {len(selection)}, pieces = {len(selection)*64}',
                      'successes ' + str({m: sum(p[m] for p in selection) for m in METHODS}),
                      'number of demonstrations ' + str(Counter(p['examples'] for p in selection)),
                      'leaves ' + str(Counter(p['leaves'] for p in selection))])
    lines.extend(str(r) for r in contrasts)
    print(*lines, sep='\n')
    (ROOT / 'report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate, list(jobs())):
            results.append(result)
            if len(results) == 10:
                save(results, False)
            if len(results) % 5 == 0 or result[0]['branch']:
                print(len(results), result[0], flush=True)
    save(results, True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    run(parser.parse_args().workers)
