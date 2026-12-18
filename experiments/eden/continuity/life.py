"""Resume J at a 30-second decision boundary or partway through an action."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

PURPOSE = Path(__file__).resolve().parents[1] / "purpose"
sys.path.insert(0, str(PURPOSE))
from yard import ARMS, N, Yard, stream
from touch import Touch

PERIOD = 480
TICK = 30
MEAL = 20
VERSION = 1


class Life:
    """A synchronized set of lives, with row-independent random access to draws."""

    def __init__(self, seed, arm, ids, model="K0", mode="solo", start=1440):
        if arm not in ARMS or model not in ("K0", "K1") or mode not in ("legacy", "solo"):
            raise ValueError("Unknown arm, model or draw mode")
        if start not in (0, 1440):
            raise ValueError("Start from I childhood (0) or J endpoint (1440)")
        self.ids = np.asarray(ids)
        if (self.ids.ndim != 1 or self.ids.dtype.kind not in "iu" or not self.ids.size
                or (self.ids < 0).any() or (self.ids >= N).any()
                or len(set(self.ids)) != self.ids.size):
            raise ValueError("Expected distinct island numbers from 0 to 1023")
        self.ids = self.ids.astype(np.int64)
        self.seed, self.arm, self.model, self.mode = seed, arm, model, mode
        self.seconds = start * TICK
        source = Yard.resume(seed, arm) if start else Yard(seed, arm)
        self.yard = Yard.__new__(Yard)
        for name, array in vars(source).items():
            setattr(self.yard, name, array[self.ids])
        self.yard.r = np.arange(len(self.ids))
        if model == "K1":
            self.yard.__class__ = Touch
            self.yard.memory = np.zeros((len(self.ids), 3, 5, 4))
        self.pending = None
        self._block = None

    def draws(self):
        """Cache only selected rows. Derive the cursor from elapsed yard time."""
        block, offset = divmod(self.seconds // TICK, PERIOD)
        if self._block != block:
            if self.mode == "legacy":
                rng = stream(self.seed, block * PERIOD + 10)
                # Keep the exact interleaving of the original 1024 islands.
                self._draws = np.stack([rng.random((N, 3))[self.ids] for _ in range(PERIOD)])
            else:
                self._draws = np.stack([
                    np.random.default_rng([7000, self.seed, int(i), block]).random((PERIOD, 3))
                    for i in self.ids], axis=1)
            self._block = block
        return self._draws[offset - (MEAL if block else 0)]

    def select(self, rows):
        """Extract/reorder lives, including pending effects, without advancing time."""
        rows = np.atleast_1d(rows)
        if rows.dtype.kind not in "iu" or rows.ndim != 1 or not rows.size or (rows < 0).any() or len(set(rows)) != len(rows):
            raise ValueError("Expected distinct non-negative row numbers")
        other = Life.__new__(Life)
        other.__dict__ = {k: v for k, v in vars(self).items() if k != "_draws"}
        other._block = None
        other.ids = self.ids[rows]
        other.yard = type(self.yard).__new__(type(self.yard))
        for k, v in vars(self.yard).items():
            setattr(other.yard, k, v[rows])
        other.yard.r = np.arange(len(rows))
        if self.pending is not None:
            other.pending = self.pending[rows]
        return other

    def run(self, seconds):
        """Commit moves at completion, meals at onset. Return only finished ticks."""
        if not isinstance(seconds, (int, np.integer)) or seconds < 0:
            raise ValueError("Expected a nonnegative whole number of seconds")
        y = self.yard
        log = []
        stop = self.seconds + int(seconds)
        while self.seconds < stop:
            tick, elapsed = divmod(self.seconds, TICK)
            meal = tick >= PERIOD and tick % PERIOD < MEAL
            if meal and not elapsed and tick % PERIOD == 0:
                y.energy += 24
                y.diet += 1
            duration = min(TICK - elapsed, stop - self.seconds)
            if elapsed + duration < TICK:
                if not meal and not elapsed:
                    self.pending = deepcopy(y).step(self.draws())
                y.at += duration
            else:
                if (tick + 1) % MEAL == 0:
                    y.energy -= 1
                if meal:
                    y.at += duration
                    record = np.column_stack((y.pos, y.obj, y.bin, np.tile([11, -1, 0, 0],
                                              (len(self.ids), 1)))).astype(np.int8)
                else:
                    y.at -= elapsed
                    record = y.step(self.draws())
                    if elapsed:
                        np.testing.assert_array_equal(record, self.pending)
                        self.pending = None
                log.append(record)
            self.seconds += duration
        return np.stack(log, axis=1) if log else np.empty((len(self.ids), 0, 9), dtype=np.int8)

    def save(self, path):
        data = dict(version=VERSION, ids=self.ids, seed=self.seed, arm=self.arm,
                    model=self.model, mode=self.mode, seconds=self.seconds)
        if self.pending is not None:
            data["pending"] = self.pending
        np.savez_compressed(path, **data, **vars(self.yard))

    @classmethod
    def load(cls, path):
        p = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION:
                raise ValueError("Unknown checkpoint version")
            for k in ("seed", "arm", "model", "mode", "seconds"):
                setattr(p, k, z[k].item())
            p.ids = z["ids"]
            p.pending = z.get("pending")
            kind = Touch if p.model == "K1" else Yard
            p.yard = kind.__new__(kind)
            for k in set(z.files) - set(vars(p)) - {"version"}:
                setattr(p.yard, k, z[k])
        p._block = None
        return p
