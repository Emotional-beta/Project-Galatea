"""003-D. Two local address ranges for the same six public floor cells."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'relay'))
from c_life import Hands, G, f, np
from garden import Days, Garden, bind
from life import LOOK as OLD_LOOK
sys.path.insert(0, str(ROOT))


BASE = 117**2
DOORS = np.array([G.index[-9, -9], G.index[9, 9]])
ENTRY = BASE + np.array([1, 7])
D = np.vstack((G.D, np.repeat(np.arange(BASE, BASE+12)[:, None], 4, axis=1)))
for entrance, door in zip(ENTRY, DOORS):
    for y in range(2):
        for x in range(-1, 2):
            i = entrance + 3*y + x
            if x > -1:
                D[i, 0] = i-1
            if x < 1:
                D[i, 1] = i+1
            if y:
                D[i, 2] = i-3
            else:
                D[i, 3] = i+3
    D[entrance, 2] = door

# For routing only: project an indoor cell onto its own garden door, then
# add the mandatory indoor walk. No ordinary yard edge enters the room.
_cells = np.arange(12)
_doors = DOORS[_cells//6]
_x = np.r_[G.X, G.X[_doors]]
_y = np.r_[G.Y, G.Y[_doors]]
_exit = np.r_[np.zeros(BASE, int), abs(_cells%3-1) + (_cells%6)//3 + 1]
LOOK = np.pad(OLD_LOOK, (0, 12), constant_values=-1)
old_before = bind(f.Tape.before, LOOK=LOOK)


def dist(pos, tree):
    """Primitive walking distance from any position to an outdoor tree."""
    return abs(_x[pos]-_x[tree]) + abs(_y[pos]-_y[tree]) + _exit[pos]


class _Routes(Garden):
    step = bind(Days.step, D=D, dist=dist)
    _garden_orient = bind(Days.orient, X=_x, Y=_y, dist=dist)

    def orient(self):
        distance, knows, available = self._garden_orient()
        r = np.flatnonzero(self.y.pos >= BASE)
        if len(r):
            tile = (self.y.pos[r]-BASE) % 6
            # First get to the middle column and take the upward exit.
            # A rear-row walker may also move up before moving sideways.
            left, right = tile%3 == 2, tile%3 == 0
            required = np.column_stack((left, right, np.ones(len(r), bool), np.zeros(len(r), bool)))
            knows[r] &= (~required | (self.seen[r] > 0)).all(1)[:, None]
            required[:, 2] = (tile >= 3) | (tile == 1)
            available[r] = (required & (self.seen[r] > 0))[:, None, :]
        return distance, knows, available


class Floor(Hands, _Routes):
    """Echo.step → Meadow.step → _Routes.step preserves H/I event order.

    The public action layer supplies play and isolates indoor rows from the
    garden-only gesture maps. The observer calls old_before for flower sight.
    """
    _decide = bind(f.Night._decide, LOOK=LOOK)
