"""003-B visual habit. No target labels or proximity value enter the motor path."""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'window'))
from common import (np, f, DAY, G, OUT as A, EXAMPLE, CFG as A_CFG, digest, token, readnp,
                    pairs, indices, save, ARMS, ALL, GROUPS, run_jobs, csvout, snapshot, check_snapshot)
from frames import X, Z, INSIDE, WindowTape, glass, action
from visual_pages import update

sys.path.insert(0, str(ROOT))
OUT = ROOT/'results'
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
STEPS = DAY*CFG['days']
SPLIT = DAY*CFG['train_days']
SITE = np.where(INSIDE[0], 0, np.where(INSIDE[1], 1, -1)).astype('i1')
# Projected object coordinate from the receiver's viewpoint. Code 9 = not seen.
KEY = np.where(SITE >= 0, (Z[SITE, np.arange(len(SITE))]*3
                - X[SITE, np.arange(len(SITE))]+1), 9).astype('i1')
# Candidate ordinary moves always stay within the orchard's homogeneous floor.
LEGAL = (G.D != np.arange(len(SITE))[:, None]).all(1) & (G.D > 24).all(1)
assert LEGAL[SITE >= 0].all()


def start(seed, arm):
    name = token(seed, arm)
    p, mind = f.restore(A, name)
    state = readnp(A/'eyes'/name)
    indices(seed, p.ids, state['ids'])
    assert state['body_hash'].item() == digest(A/'body'/name)
    assert p.tick == int(state['tick']) == CFG['start']*DAY
    mate, side, _ = pairs(seed, p.ids)
    np.testing.assert_array_equal(mate, state['mate'])
    np.testing.assert_array_equal(side, state['side'])
    return p, mind, state


def history(state):
    pages = state['pages']
    h = np.zeros((len(pages), 9, 4), 'i4')
    r, j = np.nonzero((pages['tick'] >= 0) & (pages['act'] >= 0) & (pages['act'] < 4))
    taken = pages[r, j]
    x = taken['relative_dx'] + taken['own_x']
    z = taken['relative_depth'] - taken['own_depth'] - 1
    assert (np.abs(x) <= 1).all() and ((z >= 0) & (z < 3)).all()
    np.add.at(h, (r, 3*z+x+1, taken['act']), 1)
    return h


def view_key(view):
    x, z, appearance, dx, dz = np.moveaxis(view, -1, 0)
    return np.where(appearance >= 0, 3*(dz-z-1)+x+dx+1, 9).astype('i1')


def dual(pos, target, awake, mate, side, marks, allow):
    """Two fixed windows. Do not infer a destination from an absent target."""
    site = SITE[pos]
    own = np.maximum(0, site)
    at = awake & (site >= 0)
    remote = own ^ side ^ side[mate]
    q = target[mate]
    see = at & (mate >= 0) & allow & INSIDE[remote, q]
    v = np.full((len(pos), 5), -1, 'i1')
    v[at, 0] = X[own[at], pos[at]]
    v[at, 1] = Z[own[at], pos[at]]
    v[see, 2] = marks[mate[see]]
    v[see, 3] = -X[remote[see], q[see]] - v[see, 0]
    v[see, 4] = Z[remote[see], q[see]]+1+v[see, 1]
    return v


def probability(counts):
    a, w = CFG['alpha'], CFG['weight']
    return (1-w)/4 + w*(counts+a)/(counts.sum(-1, keepdims=True)+4*a)


def choose(prob, uniform):
    return (prob.cumsum(-1)[..., :3] < uniform[..., None]).sum(-1).astype('i1')


def scalar_draws(seed, ids, begin, steps):
    first, offset = divmod(begin, DAY)
    count = (steps+offset+DAY-1)//DAY
    return np.array([np.concatenate([np.random.default_rng(
        [CFG['seed'], int(seed), int(i), first+j]).random(DAY) for j in range(count)])
        [offset:offset+steps] for i in ids])


def plain(p):
    # A reorientation can only be performed when the four movements have equal
    # sensory, hand, and activity effects. In particular, do not change a bin hit.
    here = p.y.pos
    ok = (SITE[here] >= 0) & LEGAL[here]
    r = np.flatnonzero(ok)
    dest = G.D[here[r]]
    ok[r] &= ~(dest[:, :, None] == p.y.bin[r, None, :]).any((1, 2))
    return ok


class Walker(f.Night):
    def play(self, mask, draw):
        recorder = self.observer
        here = self.y.pos.copy()
        ok = plain(self)
        act = super().play(mask, draw)
        # The old K1 updates are identical across plain directions. The parent
        # will update its direction-use counters from the final act returned here.
        selected = np.flatnonzero(mask)
        j = np.flatnonzero((act < 4) & ok[selected])
        if len(j):
            r = selected[j]
            picked = recorder.turn(self, r, act[j])
            self.y.pos[r] = G.D[here[r], picked]
            act[j] = picked
        return act


class TwoWindows(WindowTape):
    def __init__(self, p, steps, state, mode, source=None, counts=None):
        super().__init__(p, steps)
        assert mode in CFG['conditions'] + ['cold', 'shut']
        self.mode = mode
        self.enabled = (self.a if mode == 'one_a' else ~self.a if mode == 'one_b'
                        else np.full(len(p.ids), mode != 'shut'))
        self.source = source
        assert (mode == 'replay') == (source is not None)
        self.h = history(state) if counts is None else counts.copy()
        if mode == 'cold':
            self.h.fill(0)
        self.h0 = self.h.copy()
        self.u = scalar_draws(p.seed, p.ids, p.tick, steps)
        self.raw_dir = np.full(self.free.shape, -1, 'i1')
        self.probs = np.zeros(self.free.shape+(4,), 'f4')
        self.unif = np.zeros(self.free.shape, 'f8')

    def before(self, p, act):
        f.Tape.before(self, p, act)
        t = p.tick-self.begin
        self.before_position[:, t] = p.y.pos
        self.free[:, t] = act == -1
        target = p.y.pos if self.source is None else self.source[:, t]
        self.view[:, t] = dual(p.y.pos, target, (act != 13) & p.alive, self.mate,
                               self.side, self.marks, self.enabled)

    def turn(self, p, r, old):
        t = p.tick-self.begin
        self.raw_dir[r, t] = old
        u = (old+self.u[r, t])/4
        self.unif[r, t] = u
        key = view_key(self.view[r, t])
        seen = key < 9
        chance = np.full((len(r), 4), .25)
        if self.mode != 'fixed':
            chance[seen] = probability(self.h[r[seen], key[seen]])
        self.probs[r, t] = chance
        chosen = choose(chance, u)
        assert (chosen[~seen] == old[~seen]).all()
        self.h[r[seen], key[seen], chosen[seen]] += 1
        return chosen

    def advance(self, p):
        assert type(p) is f.Night
        p.__class__ = Walker
        try:
            self.capture(p)
        finally:
            p.__class__ = f.Night
        self.audit()
        return self

    def compressed(self):
        return dict(ids=self.ids, begin=self.begin, pos=self.before_position, act=action(self.trace, self.note),
                    view=self.view, mate=self.mate, side=self.side, marks=self.marks, a=self.a,
                    raw_dir=self.raw_dir, h0=self.h0, h=self.h, unif=self.unif, probs=self.probs,
                    food=self.trace[..., 12].astype('i1'), energy=self.trace[..., 6], free=self.free)
