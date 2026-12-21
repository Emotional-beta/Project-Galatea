"""003-F. Personal movement repetition and a shared disc put away after a cycle."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'recognize'))
from e_life import Daily, np
from room import ALONE, D, IDLE, TURN, probabilities
sys.path.insert(0, str(ROOT))

CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
STORED = CFG['stored_slots']
assert 0 < STORED <= np.iinfo('i1').max


def texture_history(n, prior):
    """Index by own slot, opposing slot as seen locally, marking, action."""
    history = np.zeros((n, 6, 6, 16, 6), 'i4')
    if prior is None:
        return history
    if 'texture_offsets' in prior:
        rows = np.repeat(np.arange(n), np.diff(prior['texture_offsets']))
        history.reshape(n, -1)[rows, prior['texture_keys']] = prior['texture_counts']
        return history
    pages = prior['pages']
    valid = ((pages['slot'] >= 0) & (pages['other_slot'] >= 0) & (pages['mark'] >= 0)
             & (pages['action'] >= 22) & (pages['action'] <= 27))
    r, j = np.nonzero(valid)
    seen = pages[r, j]
    np.add.at(history, (r, seen['slot'], seen['other_slot'], seen['mark'], seen['action']-22), 1)
    return history


def mix(base, legal, counts):
    available = counts.copy()
    available[:, :IDLE] *= legal
    total = available.sum(1, keepdims=True)
    w, k = CFG['habit_weight'], CFG['prior_moves']
    return np.where(total == 0, base, (1-w)*base + w*(k*base+available)/(k+total))


def sample(prob, u):
    return (prob[:, :-1].cumsum(1) < u[:, None]).sum(1)


class Workshop(Daily):
    def __init__(self, p, steps, state, mode='shared', prior=None):
        super().__init__(p, steps, state, mode, prior)
        if prior is not None:
            np.testing.assert_array_equal(prior['ids'], p.ids)
            assert prior['tick'] == self.begin
        self.texture_habit = texture_history(len(p.ids), prior)
        self.stored = (prior['stored'].copy() if prior is not None and 'stored' in prior
                       else np.zeros(len(p.ids), bool))
        self.stowed = np.zeros_like(self.free)
        self._forks = []

    def note_body(self, p, act):
        pass

    def before(self, p, act):
        self.note_body(p, act)
        super().before(p, act)
        self.stowed[:, p.tick-self.begin] = self.stored

    def distribution(self, r, slot, cue, mark, legal, routine):
        base = probabilities(legal, routine, self.habit[r, slot, cue])
        counts = np.zeros((len(r), 6), 'i4')
        seen = mark >= 0
        counts[seen] = self.texture_habit[r[seen], slot[seen], cue[seen], mark[seen]]
        return mix(base, legal, counts), base

    def inside_moves(self, p, r, t, draw):
        slot, cue, mark = self.slot[r,t], self.cue[r,t], self.shape[r,t]
        legal = np.column_stack((D[p.y.pos[r]] != p.y.pos[r,None],
                                 self.near[r,t] & (self.cool[r] == 0)))
        old, u = p.routine[r,0], draw[r,1]
        prob, base = self.distribution(r, slot, cue, mark, legal, old)
        absent = probabilities(legal, old, self.habit[r, slot, ALONE])
        # Reconstruct a device with the same visible position and marking.
        seen = self.seen[r,t]
        device_slot = np.where(seen, 5-self.slot[self.mate[r],t], ALONE)
        device, _ = self.distribution(r, slot, device_slot, mark, legal, old)
        opened = legal.copy()
        opened[:, TURN] = self.near[r,t]
        unlocked, _ = self.distribution(r, slot, cue, mark, opened, old)
        actual = sample(prob, u)
        self.intent[r,t], self.p_turn[r,t] = actual, prob[:,TURN]
        self.hidden[r,t], self.p_hidden[r,t] = sample(absent, u), absent[:,TURN]
        self.device[r,t] = sample(device, u)
        self.if_open[r,t], self.p_open[r,t] = sample(unlocked, u), unlocked[:,TURN]
        ask = (slot == 1) & seen & self.near[self.mate[r],t]
        if ask.any():
            self._forks.append((r[ask], np.full(ask.sum(), t, 'i4'), prob[ask],
                                base[ask], absent[ask], u[ask]))
        self.habit[r,slot,cue,actual] += 1
        self.texture_habit[r[seen],slot[seen],cue[seen],mark[seen],actual[seen]] += 1
        moved = actual < TURN
        p.y.pos[r[moved]] = D[p.y.pos[r[moved]],actual[moved]]
        p.routine[r,0] += .012*((actual != IDLE)-.5-old)

    def record(self, p, z, note):
        super().record(p, z, note)
        t = p.tick-1-self.begin
        completed = (self.picture[:,t] == 7) & (self.pattern == 0)
        self.cool[completed] = STORED
        self.stored = (self.stored | completed) & (self.cool > 0)

    def fork_log(self):
        empty = dict(i=np.empty(0, int), j=np.empty(0, 'i4'), p=np.empty((0,6)),
                     base=np.empty((0,6)), absent=np.empty((0,6)), u=np.empty(0))
        if not self._forks:
            return empty
        return {k: np.concatenate(v) for k, v in zip(empty, zip(*self._forks))}

    def room_data(self):
        return dict(**super().room_data(), stowed=self.stowed)

    def state(self, ids, begin, act, previous=None):
        state = super().state(ids, begin, act, previous)
        # Extra state: one bool and one int32 offset per person, one global
        # trailing offset, and 2+4 bytes per nonzero context/action count.
        flat = self.texture_habit.reshape(len(ids), -1)
        rows, keys = np.nonzero(flat)
        offsets = np.r_[0, np.bincount(rows, minlength=len(ids)).cumsum()]
        return dict(**state, stored=self.stored.copy(), texture_offsets=offsets.astype('i4'),
                    texture_keys=keys.astype('u2'), texture_counts=flat[rows, keys])
