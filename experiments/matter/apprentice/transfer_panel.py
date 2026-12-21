"""Apply learned material symmetries before contacting the fourth pair of marks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from visits import OUT, stream, read, write, observe
from aims import attempt
from effects import Effects, SENSES, readings
from evidence03 import uncertainty
from first_study import FIRM
from freeplay import decode, LIMIT
from invariance import GroupModel
import numpy as np

ROOT = OUT / 'symmetry' / 'panel'


def infer(book, pair, labels):
    x, y, contexts = [], [], []
    for ep, label in zip(book, labels, strict=True):
        for e in ep:
            x.append(label)
            y.append(SENSES.index(e.after[2:]))
            contexts.append((e.before[2:], e.move.button))
    model = GroupModel(x, y, len(SENSES), contexts)
    weights = {cue: .08 + .92 * model.overlap(pair, cue) for cue in sorted(set(labels))}
    return model, weights


def learn(book, pair, labels):
    model, weights = infer(book, pair, labels)
    _, forecast, policy = Effects(book, pair, relevance=weights).plan([FIRM], LIMIT)
    return model, weights, forecast, policy


def evaluate(job):
    key, training, tests = job
    book = [decode(r) for r in training]
    known = readings(book)
    labels = [ep[0].before[:2] for ep in book]
    row = tests[0]
    a, b = int(row['a']), int(row['b'])
    pair = observe(16, 4, a, b, 'shift', key)[2:4]
    assert len(labels) == 36 and len(set(labels)) == 3 and pair not in labels
    assert len(tests) == 4 and [int(r['cut']) for r in tests] == [4,6,10,12]
    prior = int(FIRM in known)
    order = stream(118, key).permutation(len(labels))
    hypotheses, policies = [], {}
    for name, assignment in [('hit', labels), ('broken', [labels[i] for i in order])]:
        model, weights, forecast, policy = learn(book, pair, assignment)
        policies[name] = policy
        hypotheses.append(dict(key=key, prior=prior, mode=name, first=pair[0], second=pair[1],
                               best=json.dumps(model.best), mass=model.best_mass, forecast=forecast,
                               **{f'group{"".join(map(str, g))}': w for g,w in zip(model.options, model.weights)},
                               **{f'w{i}{j}': weights.get((i,j),'') for i in (0,1) for j in (0,1)}))
    plan = dict(target=FIRM, pair=pair, policies=policies)
    cards = []
    for r in tests:
        assert int(r['prior']) == prior and (a,b) == (int(r['a']),int(r['b']))
        cut, seed = int(r['cut']), int(r['seed'])
        trace, result = attempt(key, plan, 16, cut, a, b, seed, 'shift')
        cards.append(dict(key=key, card=r['card'], prior=prior, a=a, b=b, cut=cut, seed=seed,
                          **result, pooled=int(r['pooled']), active=int(r['active']), chance=int(r['chance']),
                          steps=json.dumps(trace, separators=(',', ':'))))
    return hypotheses, cards


def main(workers):
    practice, questions = defaultdict(list), defaultdict(list)
    for r in read(OUT/'cross'/'practice.csv'):
        practice[int(r['key'])].append(r)
    for r in read(OUT/'cross'/'exam.csv'):
        if r['group'] == 'new':
            questions[int(r['key'])].append(r)
    assert set(questions) == set(practice) == set(range(5000,5096))
    jobs = [(k, practice[k], questions[k]) for k in sorted(practice)]
    models, cards = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for params, rows in pool.map(evaluate, jobs):
            models.extend(params)
            cards.extend(rows)
    write(ROOT/'models.csv', models)
    write(ROOT/'cards.csv', cards)
    comparisons, notes = [], []
    for label, keys in [('first', [k for k in sorted(practice) if questions[k][0]['prior']=='0']),
                        ('all', sorted(practice))]:
        assert len(keys) == (52 if label == 'first' else 96)
        selected = [r for r in cards if r['key'] in keys]
        dist = Counter(r['best'] for r in models if r['mode']=='hit' and r['key'] in keys)
        notes.append(f'{label} books={len(keys)}, cards={len(selected)}, most likely groups={dist}')
        outcomes = {}
        for field in ['hit','broken','pooled','active','chance']:
            successes = np.array([sum(r[field] for r in selected if r['key']==k) for k in keys])
            outcomes[field] = successes / 4.
            notes.append(f'{field}: hits={successes.sum()}, once={sum(successes>=1)}, twice={sum(successes>=2)}')
            if field != 'hit':
                comparisons.append(dict(subset=label, versus=field,
                                        **uncertainty(outcomes['hit'] - outcomes[field])))
    write(ROOT/'contrasts.csv', comparisons)
    notes.extend(str(c) for c in comparisons)
    print(*notes, sep='\n')
    (ROOT/'report.txt').write_text('\n'.join(notes)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
