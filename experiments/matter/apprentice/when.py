"""When to cool: a bound for all stopping rules with the hand reading hidden."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json

from visits import OUT, stream, read, write
from panel import Panel
from freeplay import wiring, sight, LIMIT
from craft_rules import act, ROOT
from sequence import Command, fit_row
import numpy as np

WAITS = LIMIT - 1


def play(job):
    rule, rep, seed, cut = job
    n = rule['n']
    pair = (rule['first'], rule['second'])
    tree = rule['tree']
    target = tuple(map(int, rule['target']))
    # The displayed rule has three actions. Check the exact tree used by this case.
    assert (tree['field'], tree['threshold']) == ('warm', 0)
    assert (tree['high']['field'], tree['high']['threshold']) == ('hand', 2)
    heat, wait, cool = (Command(*leaf['move']) for leaf in
                        (tree['low'], tree['high']['low'], tree['high']['high']))
    matrix = wiring(rule['key'])
    assert [matrix[m.button] for m in (heat, wait, cool)] == [1, 3, 2]
    panel = Panel(n, cut, rule['a'], rule['b'], seed, matrix, rule['grain'])

    def press(p, command):
        m = fit_row(command, n, cut)
        p.press(m.button, cut + m.offset, m.power)
        assert p.w.residual() == 0
        return sight(p, *pair)

    assert act(tree, sight(panel, *pair)) == heat
    before, after, hits, stop = [], [], [], -1
    for t in range(WAITS):
        reading = press(panel, heat if t == 0 else wait)
        before.append(reading[2:])
        result = press(deepcopy(panel), cool)
        after.append(result[2:])
        hits.append(int(result[3:] == target))
        move = act(tree, reading)
        assert move == wait or move == cool
        if move == cool and stop < 0:
            stop = t
    return dict(rep=rep, cut=cut, seed=seed, stop=stop, rule=int(stop >= 0 and hits[stop]),
                possible=int(any(hits)), **{f'wait{i}': h for i, h in enumerate(hits)},
                before=json.dumps(before, separators=(',', ':')),
                after=json.dumps(after, separators=(',', ':')), residual=0)


class Bounds:
    """First aggregate at each information set, then choose stop or continuation."""
    def __init__(self, rows):
        self.cuts = np.array([r['cut'] for r in rows])
        self.outcomes = np.array([[r[f'wait{i}'] for i in range(WAITS)] for r in rows])
        self.rule = np.array([r['rule'] for r in rows])
        self.visits, self.parents = [], []
        signatures = [(r['cut'],) for r in rows]
        traces = [json.loads(r['before']) for r in rows]
        # Equal observable prefixes must lead to the same choice.
        for t in range(WAITS):
            signatures = [s + tuple(b[t][:3]) for s, b in zip(signatures, traces)]
            _, first, group = np.unique(signatures, axis=0, return_index=True, return_inverse=True)
            group = group.reshape(-1)
            if t:
                self.parents.append(self.visits[-1][first])
            self.visits.append(group)
        self.seams = np.unique(self.cuts, return_inverse=True)[1].reshape(-1)
        self.sizes = [int(g.max()+1) for g in self.visits]
        self.nseams = int(self.seams.max()+1)

    def score(self, weights):
        by_cut = np.stack([np.bincount(self.seams, weights*o, minlength=self.nseams)
                           for o in self.outcomes.T])
        fixed = by_cut.sum(axis=1).max()
        fitted = by_cut.max(axis=0).sum()
        for t in reversed(range(WAITS)):
            now = np.bincount(self.visits[t], weights*self.outcomes[:, t], minlength=self.sizes[t])
            if t == WAITS-1:
                best = now
            else:
                later = np.bincount(self.parents[t], best, minlength=self.sizes[t])
                best = np.maximum(now, later)
        seen = best.sum()
        ceiling = weights @ self.outcomes.max(axis=1)
        assert fixed <= fitted <= seen <= ceiling
        return np.array([weights @ self.rule, fixed, fitted, seen, ceiling], dtype=int)


def summarize(rows, label):
    b = Bounds(rows)
    names = ['short', 'fixed', 'by_cut', 'history_without_hand', 'any_time']
    counts = b.score(np.ones(len(rows), dtype=int))
    out = dict(total=len(rows), **dict(zip(names, map(int, counts))),
               by_wait=b.outcomes.sum(axis=0).tolist(),
               by_seam={int(c): b.outcomes[b.cuts == c].sum(axis=0).tolist()
                        for c in np.unique(b.cuts)},
               stop={int(k): int(v) for k, v in sorted(Counter(r['stop'] for r in rows).items())})
    if label == 'fresh':
        g = stream(112)
        groups = [np.flatnonzero(b.cuts == c) for c in np.unique(b.cuts)]
        samples = []
        for _ in range(5000):
            picks = np.concatenate([g.choice(ix, size=len(ix)) for ix in groups])
            scores = b.score(np.bincount(picks, minlength=len(rows)))
            samples.append((scores[0]-scores[1:])/len(rows))
        out['paired_95'] = {m: np.percentile(s, [2.5,97.5]).tolist()
                            for m,s in zip(names[1:], np.array(samples).T)}
    print(label, out, flush=True)
    return out


def main(workers):
    rules = json.loads((ROOT/'rules.json').read_text(encoding='utf8'))
    def selected(r):
        return (r['branch'], int(r['first']), int(r['second'])) == ('3', 1, 0)
    rule, = [r for r in rules if selected(r)]
    old = [r for r in read(ROOT / 'cards.csv') if selected(r)]
    assert len(old) == 64
    fresh = [int(stream(111, rule['key'], 1, 0, i).integers(1,2**31)) for i in range(1024)]
    assert len(set(fresh + [int(r['seed']) for r in old])) == len(old) + len(fresh)
    tasks = [(rule, i, int(r['seed']), int(r['cut'])) for i,r in enumerate(old)]
    tasks += [(rule, i, seed, (3,5,7,9)[i%4]) for i,seed in enumerate(fresh)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(play, tasks, chunksize=8))
    assert all(int(r['hit']) == t['rule'] and int(r['original']) == t['wait1']
               for r, t in zip(old,results))
    reports = {}
    for label, rows in [('first64', results[:64]), ('fresh', results[64:])]:
        write(ROOT / f'when_{label}.csv', rows)
        reports[label] = summarize(rows, label)
    (ROOT / 'when.json').write_text(json.dumps(reports, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
