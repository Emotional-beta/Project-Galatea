"""Run from any directory with Python and Node. Compare all browser state arrays to core.py."""
import json
import subprocess
import numpy as np
from study import HERE, seeds, active_bands
from core import Rules, World
from samples import strip, immersed, escape, spanning, impulse
from sheet import network_conductance

NODE = """
const W = require('./workshop.js');
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const results = cases.map(({id, control, operations}) => {
  const scene = W.scenes.find(s => s.id === id);
  const w = W.create(id, scene.seed, control);
  return operations.map(([op, ...args]) => {
    if (op) W[op](w, ...args);
    const state = {tick:w.tick, rng:w.rng, start:w.start, ...W.read(w)};
    for (const key of ['z','h','b','deg','ids','counters']) state[key] = Array.from(w[key]);
    return state;
  });
});
process.stdout.write(JSON.stringify(results));
"""


def prepare(name, seed, control):
    if name == 'front':
        return strip(seed, Rules(trap=control))
    if name == 'sheet':
        return strip(seed, width=16, height=16, bonded=True)
    if name == 'bath':
        return immersed(seed, fill=0 if control else 4)
    cases = json.loads((HERE.parent/'results/seeded.json').read_text(encoding='utf-8'))
    old = next(c for c in cases if c['width'] == 8)
    assert old['seed'] == 41000
    grid = np.array([[' +-x'.index(c) for c in row] for row in old['opposite']['grid']])
    return World(grid.T if control else grid, seed, True, Rules(freeze=True, mobility=0))


def compare(w, name, state, context):
    w.check()
    if name == 'front':
        metric = active_bands(w)[-1]
    elif name == 'sheet':
        metric = np.count_nonzero(w.ids != np.arange(w.size))
    elif name == 'bath':
        metric = round(96*escape(w))
    else:
        metric = w.shape(w.h)[:, -4:].sum()
    values = dict(tick=w.tick, rng=w.rng, start=w.start, links=w.b.sum(), heat=w.h.sum(),
                  stored=w.binding(), external=w.external, residual=w.residual(),
                  free=(w.deg == 0).sum(), span=spanning(w), removed=w.counters[2], metric=metric)
    if name == 'sheet':
        values['vertical'] = network_conductance(*w.adjacency()) > 0
    for key, expected in values.items():
        assert state[key] == expected, (context, key, state[key], expected)
    for key in ('z', 'h', 'b', 'deg', 'ids', 'counters'):
        np.testing.assert_array_equal(state[key], getattr(w, key), err_msg=f'{context} {key}')


def replay(case, states):
    name, control = case['id'], case['control']
    w = prepare(name, case['seed'], control)
    sites = np.arange(w.size)
    start = None
    for (op, *args), state in zip(case['operations'], states, strict=True):
        if op == 'trigger':
            start = w.tick
            if name == 'front':
                w.apply([6*w.width], 12)
            elif name == 'prior':
                impulse(w, 64, 1)
            else:
                w.apply(sites, 10 if name == 'sheet' else 6)
        elif op == 'step':
            for _ in range(args[0]):
                w.step()
                if name == 'sheet' and start is not None:
                    age = w.tick-start
                    if not control and age in range(104, 353, 8):
                        w.apply(sites, -1)
                    if age == (96 if control else 352):
                        w.apply(sites, 0, clamp=True)
        elif op == 'brush':
            center, radius, amount = args
            y, x = divmod(sites, w.width)
            cy, cx = divmod(center, w.width)
            w.apply(sites[np.hypot(y-cy, x-cx) <= radius], amount)
        compare(w, name, state, (name, control, w.tick, op))


def main():
    cases = []
    for group, (name, count, duration) in enumerate([
            ('front', 128, 384), ('sheet', 96, 352), ('bath', 96, 512), ('prior', 256, 256)], 1):
        seed = int(seeds(group, count)[0])
        ops = [('',), ('trigger',)]
        previous = 0
        for tick in sorted({1, 8, 95, 96, 103, 104, 128, 192, duration-1, duration}):
            ops.append(('step', tick-previous))
            previous = tick
        ops.extend([('brush', 0, 3, 7), ('brush', 1, 2, -20), ('brush', 113, 0, 13),
                    ('brush', 113, 1, -3), ('step', 11)])
        if name == 'sheet':
            ops.extend([('trigger',), ('step', 57), ('trigger',), ('step', 95),
                        ('step', 1), ('step', 8), ('step', 248)])
        for control in (False, True):
            cases.append(dict(id=name, seed=seed, control=control, operations=ops))
    states = json.loads(subprocess.check_output(
        ['node', '-e', NODE], input=json.dumps(cases).encode(), cwd=HERE))
    for case, trajectory in zip(cases, states, strict=True):
        replay(case, trajectory)
    print(f'Python/Node parity passed for {len(cases)} trajectories, {sum(map(len, states))} states.')


if __name__ == '__main__':
    main()
