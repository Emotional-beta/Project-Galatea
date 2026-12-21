"""003-E visits. Only the public table changes partners at the daily boundary."""
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'table'))
from room import ALONE, CFG, DAY, EXAMPLE, Hall, np, seq
sys.path.insert(0, str(ROOT))

FIRST_DAY = CFG['start'] + CFG['days']
SCHEDULE_SEED = 303401
TIE_SEED = 303402


def roster(seed, ids, side):
    """Return two row involutions and the lowest birth ID in each quartet."""
    if seed == EXAMPLE or len(ids) % 4 or len(np.unique(ids)) != len(ids):
        raise ValueError('Expected complete birth quartets')
    groups = np.argsort(ids).reshape(-1, 4)
    pairs = groups.reshape(-1, 2)
    if not np.all(np.sort(side[pairs], axis=1) == [-1, 1]):
        raise ValueError('Each original pair needs two opposite table sides')
    home = np.empty(len(ids), int)
    home[pairs] = pairs[:, ::-1]
    group = np.empty_like(ids)
    group[groups] = ids[groups[:, :1]]
    anchor = groups[side[groups] == 1].reshape(-1, 2)
    visitor = home[anchor[:, ::-1]]
    guest = np.empty_like(home)
    guest[anchor], guest[visitor] = visitor, anchor
    return home, guest, group


class GuestHall(Hall):
    def __init__(self, p, steps, state, mode='shared', prior=None):
        if mode != 'shared' or p.seed == EXAMPLE:
            raise ValueError('Visits require shared tables and complete quartets')
        super().__init__(p, steps, state, mode, prior)
        home, guest, self.group = roster(p.seed, p.ids, self.table_side)
        np.testing.assert_array_equal(home, self.mate)
        groups, inverse = np.unique(self.group, return_inverse=True)
        phase = np.array([np.random.default_rng([SCHEDULE_SEED, p.seed, int(g)]).integers(2)
                          for g in groups], 'i1')
        day = (self.begin + np.arange(steps)) // DAY - FIRST_DAY
        self.condition = phase[inverse, None] ^ np.isin(day % 4, [1, 2])
        self.partner = np.where(self.condition, guest[:, None], home[:, None])
        self.switched = np.zeros((len(p.ids), steps), bool)
        self.switched[:, 1:] = self.condition[:, 1:] != self.condition[:, :-1]
        self._previous = home
        if prior is not None and 'desk_partner_id' in prior:
            saved = prior['desk_partner_id']
            self._previous = np.where(saved == p.ids[home], home, guest)
            np.testing.assert_array_equal(saved, p.ids[self._previous])
        if steps:
            self.switched[:, 0] = self.partner[:, 0] != self._previous
        # Draw one coin per physical table and slot, keyed to its anchor.
        anchors = np.flatnonzero(self.table_side == 1)
        self.lottery[anchors] = seq(TIE_SEED, p.seed, p.ids[anchors], p.tick, steps, .5)
        self.lottery[self.partner[anchors], np.arange(steps)] = ~self.lottery[anchors]

    def before(self, p, act):
        t = p.tick - self.begin
        partner = self.partner[:, t]
        incoming = np.flatnonzero(self.switched[:, t] & (self.table_side == -1))
        if len(incoming):
            anchor = partner[incoming]
            previous = self.partner[:, t-1] if t else self._previous
            # A newcomer did not cause any outstanding cooldown at this desk.
            self.last_other[incoming] = self.last_other[anchor] | self.last_other[previous[anchor]]
            self.cool[incoming] = self.cool[anchor]
            self.pattern[incoming] = self.pattern[anchor]
        # Keep the original glass partner through all outdoor observation.
        super().before(p, act)
        slot = self.slot[:, t]
        visible = (slot >= 0) & (act != 13) & p.alive & (slot[partner] >= 0)
        self.seen[:, t] = visible
        self.cue[:, t] = np.where(visible, 5-slot[partner], ALONE)
        self.shape[:, t] = np.where(visible, self.marks[partner], -1)

    @contextmanager
    def _table(self, t):
        original = self.mate
        self.mate = self.partner[:, t]
        try:
            yield
        finally:
            self.mate = original

    def inside_moves(self, p, r, t, draw):
        with self._table(t):
            super().inside_moves(p, r, t, draw)

    def record(self, p, z, note):
        with self._table(p.tick-1-self.begin):
            super().record(p, z, note)

    def room_data(self):
        return dict(**super().room_data(), partner=self.partner, condition=self.condition,
                    group=self.group, switched=self.switched)

    def state(self, ids, begin, act, previous=None):
        data = super().state(ids, begin, act, previous)
        data['desk_partner_id'] = ids[self.partner[:, -1] if self.partner.shape[1] else self._previous]
        return data
