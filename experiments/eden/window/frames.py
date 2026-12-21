"""Before any resident moves, form a view from the two local positions."""
from common import f, np, G, CFG, pairs, appearance, EXAMPLE

CENTERS = np.array(f.w.f.CFG['centers'][:2])
WIDTH = CFG['window_width']
DEPTH = CFG['window_depth']
assert WIDTH == DEPTH == 3
# Rotating the two orchard windows into their common local frame keeps
# each window at negative local y. Horizontal coordinates reverse at the glass.
X = (G.X[None, :] - CENTERS[:, :1]).astype('i2')
Z = (G.Y[None, :] - CENTERS[:, 1:2] + 1).astype('i2')
INSIDE = (abs(X) <= 1) & (Z >= 0) & (Z < DEPTH)
EDGE = INSIDE & (~INSIDE[:, G.D]).any(-1)
assert np.all(INSIDE.sum(1) == 9)
assert np.all((G.D[INSIDE.any(0)] != np.flatnonzero(INSIDE.any(0))[:, None]).all())


def glass(pos, awake, side, mate, marks, allow=True):
    """Only the observer's sleep/occlusion masks its view. No partner action codes."""
    x, z, inside = X[side, pos], Z[side, pos], INSIDE[side, pos]
    local = inside & awake
    visible = local & inside[mate] & (mate >= 0) & allow
    frame = np.full((len(pos), 5), -1, 'i1')
    frame[local, 0], frame[local, 1] = x[local], z[local]
    r = np.flatnonzero(visible)
    q = mate[r]
    frame[r, 2] = marks[q]
    frame[r, 3] = -x[r]-x[q]
    frame[r, 4] = z[r]+z[q]+1
    return frame


def action(trace, note):
    # K1 can report 10 both for resting and for a workshop gesture.
    return np.where(note[..., 3] >= 0, 16+note[..., 3], trace[..., 5]).astype('i1')


def positions(tape):
    return np.column_stack((tape.start, tape.trace[:, :-1, 0])).astype('i2')


class WindowTape(f.Tape):
    def __init__(self, body, steps, allow=True):
        super().__init__(body, steps)
        self.mate, self.side, self.a = pairs(body.seed, body.ids)
        self.marks = appearance(body.seed, body.ids)
        self.allow = allow
        self.view = np.full((len(body.ids), steps, 5), -1, 'i1')
        self.before_position = np.empty((len(body.ids), steps), 'i2')
        self.free = np.zeros((len(body.ids), steps), bool)

    def before(self, p, act):
        super().before(p, act)
        t = p.tick-self.begin
        self.free[:, t] = act == -1
        self.before_position[:, t] = p.y.pos
        self.view[:, t] = glass(p.y.pos, (act != 13) & p.alive, self.side, self.mate,
                                  self.marks, self.allow)

    def audit(self):
        np.testing.assert_array_equal(self.before_position, positions(self))
        np.testing.assert_array_equal(self.free, self.trace[:, :, 5] <= 10)
        assert not (self.view[:, :, 2][self.trace[:, :, 5] == 13] >= 0).any()
        assert not (self.view[:, :, 2][self.view[:, :, 1] < 0] >= 0).any()
        assert np.isfinite(self.trace).all()
        assert (self.trace[:, :, 8:10] >= 0).all()
        assert np.all((self.note[:, :, 3] < 0) | (self.trace[:, :, 5] == 10))


def views_after_replay(pos, sleep, side, mate, marks, shift=0):
    """Independent reconstruction from recorded positions, no hidden action data."""
    sx = G.X[pos] - CENTERS[side, 0, None]
    sz = G.Y[pos] - CENTERS[side, 1, None] + 1
    inside = (abs(sx) <= 1) & (sz >= 0) & (sz <= 2)
    local = inside & ~sleep
    # Missing source at the head of a delayed replay stays missing.
    qx, qz, target = (np.roll(v[mate], shift, axis=1) for v in (sx, sz, inside))
    if shift:
        target[:, :shift] = False
    valid = local & target & (mate[:, None] >= 0)
    return np.stack((np.where(local, sx, -1), np.where(local, sz, -1),
                     np.where(valid, marks[mate, None], -1),
                     np.where(valid, -sx-qx, -1), np.where(valid, sz+qz+1, -1)), -1).astype('i1')
