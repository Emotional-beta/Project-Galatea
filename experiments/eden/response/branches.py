"""Controlled three-tick replay. Run python -B branches.py 12908 stable 432."""
import argparse
from copy import deepcopy

from motion import (np, start, TwoWindows, Walker, f, SITE, G, dual, view_key,
                    action, OUT, ARMS, csvout, token)

equal = np.testing.assert_array_equal


class Branch(TwoWindows):
    """Force only an already selected plain move. Swap only the return image."""
    target = None
    force = None

    def turn(self, p, r, old):
        chosen = super().turn(p, r, old)
        if p.tick == self.begin and self.force is not None:
            j = self.force[r] >= 0
            rows = r[j]
            keys = view_key(self.view[rows, 0])
            assert (keys < 9).all()
            # Correct the habit increment made for the original action.
            self.h[rows, keys, chosen[j]] -= 1
            chosen[j] = self.force[rows]
            self.h[rows, keys, chosen[j]] += 1
        return chosen

    def before(self, p, act):
        super().before(p, act)
        if p.tick == self.begin + 2 and self.target is not None:
            rows, positions = self.target
            target = p.y.pos.copy()
            target[self.mate[rows]] = positions
            self.view[:, 2] = dual(p.y.pos, target, (act != 13) & p.alive,
                                   self.mate, self.side, self.marks, self.enabled)


def _copy(p):
    # Never retain a live observer on a fork.
    body = deepcopy(p, {id(p.observer): None} if hasattr(p, 'observer') else {})
    vars(body).pop('observer', None)
    body.__class__ = f.Night
    return body


def replay(p, counts, initiators):
    """Replay from a pre-action Night and its current counts. Initiators are row indices."""
    rows = np.asarray(initiators, dtype=int)
    if not len(rows):
        return []
    template = Branch(p, 3, None, 'live', counts=counts)
    mates = template.mate[rows]
    if (mates < 0).any() or np.intersect1d(rows, mates).size or len(np.unique(rows)) != len(rows):
        raise ValueError('Use one initiator per pair per replay')
    dest = G.D[p.y.pos[rows]]
    legal = SITE[dest] == SITE[p.y.pos[rows], None]
    assert (legal.sum(1) >= 2).all()
    directions = np.sort(np.where(legal, np.arange(4), 4), axis=1)[:, :2]

    def simulate(forced=None, replacement=None):
        tape = deepcopy(template)
        if forced is not None:
            tape.force = np.full(len(p.ids), -1, 'i1')
            tape.force[rows] = forced
        tape.target = replacement
        tape.advance(_copy(p))
        tape.actions = action(tape.trace, tape.note)
        return tape

    natural = simulate()
    pair = np.r_[rows, mates]
    assert (natural.view[pair, 0, 2] >= 0).all() and natural.free[pair, 0].all()
    assert (natural.raw_dir[rows, 0] >= 0).all()
    runs = [simulate(d) for d in directions.T]
    results = []
    for branch, own in enumerate(runs):
        other = runs[1-branch]
        equal(own.actions[rows, 0], directions[:, branch])
        equal(own.actions[mates, 0], natural.actions[mates, 0])
        equal(own.unif[:, 0], natural.unif[:, 0])
        equal(own.raw_dir[mates, 1], other.raw_dir[mates, 1])
        equal(own.unif[mates, 1], other.unif[mates, 1])
        matches = own.actions[rows, 0] == natural.actions[rows, 0]
        unchanged = np.r_[rows[matches], mates[matches]]
        for name in ('trace','note','view','h'):
            equal(getattr(own, name)[unchanged], getattr(natural, name)[unchanged])
        same = simulate(directions[:, branch], (rows, own.before_position[mates, 2]))
        for name in ('trace','note','view','h','unif'):
            equal(getattr(same, name), getattr(own, name))
        swap = simulate(directions[:, branch], (rows, other.before_position[mates, 2]))
        equal(swap.trace[:, :2], own.trace[:, :2])
        equal(swap.before_position, own.before_position)
        equal(swap.unif, own.unif)
        equal(swap.raw_dir, own.raw_dir)
        equal(swap.trace[mates], own.trace[mates])
        for r, q in zip(rows, mates):
            recv, alt = own.actions[q, 1], other.actions[q, 1]
            back, changed = own.actions[r, 2], swap.actions[r, 2]
            visible = own.view[r, 2, 2] >= 0 and swap.view[r, 2, 2] >= 0
            assert back == changed or recv != alt
            results.append(dict(
                seed=p.seed, arm=p.arm, tick=p.tick, initiator=p.ids[r], partner=p.ids[q],
                branch=branch, natural=natural.actions[r, 0], forced=own.actions[r, 0],
                natural_match=int(own.actions[r, 0] == natural.actions[r, 0]),
                receiver_input=view_key(own.view[q, 1]), alternate_input=view_key(other.view[q, 1]),
                receiver=recv, alternate=alt, receiver_changed=int(recv != alt),
                own_input=view_key(own.view[r, 2]), swapped_input=view_key(swap.view[r, 2]),
                own_action=back, swapped_action=changed, both_visible=int(visible),
                broad=int(back != changed), strict=int(back != changed and visible)))
    return results


def run(seed=12908, arm='stable', steps=432):
    """First opportunity per actor in an uninterrupted live history, both directions."""
    if steps < 3:
        raise ValueError('Need at least three ticks')
    p, _, state = start(seed, arm)
    main = TwoWindows(p, steps, state, 'live')
    pending = np.ones(len(p.ids), bool)
    results = []
    for t in range(steps-2):
        checkpoint, counts = _copy(p), main.h.copy()
        p.__class__ = Walker
        try:
            main.capture(p, 1)
        finally:
            p.__class__ = f.Night
        free = main.free[:, t] & (main.view[:, t, 2] >= 0)
        eligible = pending & free & free[main.mate] & (main.raw_dir[:, t] >= 0)
        for side in (main.a, ~main.a):
            results.extend(replay(checkpoint, counts, np.flatnonzero(eligible & side)))
        pending[eligible] = False
    main.advance(p)
    act = action(main.trace, main.note)
    index = {i:r for r,i in enumerate(p.ids)}
    for row in results:
        i, j = index[row['initiator']], index[row['partner']]
        t = row['tick']-main.begin
        assert row['natural'] == act[i,t]
        if row['natural_match']:
            assert (row['receiver'], row['own_action']) == (act[j,t+1], act[i,t+2])
    live = OUT/'raw'/'live'/token(seed, arm)
    if live.exists():
        with np.load(live) as source:
            equal(source['ids'], p.ids)
            equal(source['act'][:, :steps], act)
            equal(source['view'][:, :steps], main.view)
            equal(source['pos'][:, :steps], main.before_position)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('steps', type=int)
    args = parser.parse_args()
    rows = run(args.seed, args.arm, args.steps)
    if rows:
        csvout(OUT/f'branches-{args.seed}-{args.arm}.csv', rows)
    print('starts', len(rows)//2, 'natural matches', sum(r['natural_match'] for r in rows),
          'strict', sum(r['strict'] for r in rows), 'broad', sum(r['broad'] for r in rows))
