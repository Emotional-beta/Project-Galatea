"""Follow up the selected signal with narrower tasks and a new draw."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from visits import OUT, read, write, stream, observe
from effects import Effects
from evidence03 import uncertainty
from first_study import FIRM
from freeplay import LIMIT, decode, wiring, sight
from panel import Panel
from sequence import Edge, next_move
from signal_choice import compare
import numpy as np

SOURCE = OUT/'symmetry'/'selective'
ROOT = OUT/'symmetry'/'uses'
USES = (('light',2),('light',8),('cold',3),('cold',8),('firm',8))


def done(view, goal):
    if goal == 'light':
        return bool(view.light)
    if goal == 'cold':
        return bool(view.light and not view.warm)
    if goal == 'firm':
        return view[3:] == FIRM
    raise ValueError('unknown goal')


def choose(model, goal):
    terminal = np.array([done(v,goal) for v in model.states])
    value = terminal.astype(float)
    actions = {}
    for left in range(1,LIMIT+1):
        q = .94 * (model.transition @ value)
        value = np.where(terminal, 1., q.max(axis=1))
        for i, j in enumerate(q.argmax(axis=1)):
            if not terminal[i] and value[i] > 0:
                actions[model.states[i],left] = model.moves[j]
    return actions


def plans(book, pair, weights):
    model = Effects(book, pair, relevance=weights)
    tables = {goal:choose(model,goal) for goal in ('firm','light','cold')}
    assert tables['firm'] == model.plan([FIRM],LIMIT)[2]
    return tables


def test(key, pair, a, b, cut, seed, goal, budget, policy):
    panel = Panel(16,cut,a,b,seed,wiring(key),'shift')
    v = sight(panel,*pair)
    rng = stream(93,key,seed)
    path = []
    for left in range(budget,0,-1):
        move = next_move(policy,v,left,16,cut,rng)
        panel.press(move.button,move.offset+cut,move.power)
        after = sight(panel,*pair)
        path.append(Edge(v,move,after))
        v = after
        if done(v,goal):
            break
    assert panel.w.residual() == 0
    return path, int(done(v,goal))


def evaluate(job):
    key, history, first, old = job
    book = list(map(decode,history))
    labels = [ep[0].before[:2] for ep in book]
    a,b = int(first['a']), int(first['b'])
    pair = observe(16,4,a,b,'shift',key)[2:4]
    shuffled = [labels[i] for i in stream(118,key).permutation(len(labels))]
    assert pair not in labels
    methods = {}
    for name, cues in [('hit',labels), ('broken',shuffled), ('pooled',None)]:
        if cues is None:
            weights = {s:1. for s in set(labels)}
        else:
            weights, info = compare(book,pair,cues)
            assert json.loads(old[name]['distribution']) == info['distribution']
        methods[name] = plans(book,pair,weights)
        before, hit = test(key,pair,a,b,4,int(first['seed']),'firm',8,methods[name]['firm'])
        assert hit == int(first[name])
        if name == 'hit':
            assert before == decode(first)
    rows = []
    for j,cut in enumerate((4,6,10,12)):
        seed = int(stream(120,key,j).integers(1,2**31))
        for stage,limit in USES:
            r = dict(key=key,card=j,prior=first['prior'],goal=stage,budget=limit,
                     cut=cut,seed=seed,a=a,b=b,residual=0)
            for name,tables in methods.items():
                path,hit = test(key,pair,a,b,cut,seed,stage,limit,tables[stage])
                r[name] = hit
                r[name+'_steps'] = json.dumps(path,separators=(',',':'))
            rows.append(r)
    return rows


def main(workers):
    books, first, old = defaultdict(list), {}, defaultdict(dict)
    for r in read(SOURCE/'practice.csv'):
        books[int(r['key'])].append(r)
    for r in read(SOURCE/'cards.csv'):
        if int(r['card']) == 0:
            first[int(r['key'])] = r
    for r in read(SOURCE/'models.csv'):
        old[int(r['key'])][r['mode']] = r
    jobs = [(k,books[k],first[k],old[k]) for k in sorted(books)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(evaluate,jobs):
            rows.extend(batch)
    write(ROOT/'cards.csv',rows)
    contrasts = []
    for goal,budget in USES:
        selected = [r for r in rows if (r['goal'],r['budget']) == (goal,budget)]
        assert len(selected) == 4*len(books) == 384
        for alt in ('pooled','broken'):
            effect = np.array([np.mean([r['hit']-r[alt] for r in selected if r['key']==k])
                               for k in sorted(books)])
            contrasts.append(dict(goal=goal,budget=budget,comparison=alt,
                                   hit=sum(r['hit'] for r in selected),other=sum(r[alt] for r in selected),
                                   **uncertainty(effect)))
    write(ROOT/'contrasts.csv',contrasts)
    print(*contrasts,sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args().workers)
