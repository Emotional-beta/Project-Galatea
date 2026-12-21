"""New learners taking an unseen pair directly to the panel, without a test piece."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json

from visits import OUT, stream, write, observe
from freeplay import Explorer, wiring, enter, LIMIT
from probe_practice import supplies, heldout
from first_study import BUDGET, FIRM
from aims import attempt
from effects import Effects, readings
from evidence03 import uncertainty
from signal_choice import compare
import numpy as np

ROOT = OUT / 'symmetry' / 'selective'
USERS = range(6100,6196)


def validate(key):
    missing = heldout(key)
    raw, book = [], []
    explorer = Explorer()
    for i, cut, a, b, seed in islice(supplies(key), BUDGET):
        episode, row = enter(key, i, explorer)
        assert (a,b) != missing and (row['a'],row['b'],row['cut'],row['seed']) == (a,b,cut,seed)
        assert row['residual'] == 0
        book.append(episode)
        raw.append(row)
    labels = [ep[0].before[:2] for ep in book]
    pair = observe(16,4,*missing,'shift',key)[2:4]
    assert len(book) == 36 and len(set(labels)) == 3 and pair not in labels
    prior = int(FIRM in readings(book))
    shuffled = [labels[i] for i in stream(118,key).permutation(len(labels))]
    policies, models = {}, []
    for name, cues in [('hit',labels), ('broken',shuffled), ('pooled',None)]:
        if cues is None:
            weights = {s:1. for s in set(labels)}
        else:
            weights, info = compare(book, pair, cues)
        _, score, policies[name] = Effects(book, pair, relevance=weights).plan([FIRM],LIMIT)
        if cues is not None:
            # Decode the chosen key for the audit only after learning and planning.
            meta = dict(key=key, prior=prior, first=pair[0], second=pair[1], mode=name,
                        forecast=score, operation=wiring(key)[info['button']])
            for k in ('best','attention','distribution'):
                info[k] = json.dumps(info[k],separators=(',',':'))
            models.append(dict(**meta, **info, **{f'w{i}{j}':weights.get((i,j),'')
                                                  for i in (0,1) for j in (0,1)}))
    cards = []
    for index,cut in enumerate((4,6,10,12)):
        seed = int(stream(97,key,index).integers(1,2**31))
        plan = dict(pair=pair, target=FIRM, policies=policies)
        path, result = attempt(key, plan, 16, cut, *missing, seed, 'shift')
        cards.append(dict(key=key, prior=prior, card=index, cut=cut, a=missing[0], b=missing[1],
                          seed=seed, **result, steps=json.dumps(path,separators=(',',':'))))
    return raw, models, cards


def report(models, cards):
    notes, contrasts = [], []
    for group, answers in [('first',[r for r in cards if not r['prior']]),('all',cards)]:
        keys = sorted({r['key'] for r in answers})
        assert len(answers) == 4 * len(keys)
        notes.append(f'{group}: learners={len(keys)}, pieces={len(answers)}')
        for name in ('hit','broken'):
            by = [r for r in models if r['key'] in keys and r['mode'] == name]
            notes.append(f'{name}: groups {Counter(r["best"] for r in by)}')
            notes.append(f'leading button operation, output field {Counter((r["operation"],r["field"]) for r in by)}')
            notes.append(f'selective posterior > 0.5 in {sum(r["null"] < .5 for r in by)}, '
                         f'leading signal > 0.5 in {sum(r["evidence"]>.5 for r in by)}')
        scores = {}
        for name in ('hit','broken','pooled'):
            hits = np.array([sum(r[name] for r in answers if r['key']==k) for k in keys])
            scores[name] = hits / 4.
            notes.append(f'{name}: {hits.sum()} successes, once {sum(hits>=1)}, twice {sum(hits>=2)}')
            if name != 'hit':
                contrasts.append(dict(subset=group, versus=name,
                                      **uncertainty(scores['hit'] - scores[name])))
        clean = sum(r['hit'] and not r['fallback'] for r in answers)
        notes.append(f'{clean} successes used no fallback')
    notes.extend(str(r) for r in contrasts)
    write(ROOT/'contrasts.csv', contrasts)
    (ROOT/'report.txt').write_text('\n'.join(notes)+'\n', encoding='utf8')
    print(*notes, sep='\n')


def main(workers):
    models, cards, training = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows, params, tests in pool.map(validate, USERS):
            training.extend(rows)
            models.extend(params)
            cards.extend(tests)
    write(ROOT/'practice.csv',training)
    write(ROOT/'models.csv',models)
    write(ROOT/'cards.csv',cards)
    report(models,cards)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
