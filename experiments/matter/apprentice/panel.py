"""An open-ended kiln session with four rewired keys."""
from bisect import bisect_right
from operator import index
from typing import NamedTuple

import numpy as np

import bench


class Signals(NamedTuple):
    turned: int
    warm: int
    lamp: int
    touch: int


class Panel:
    def __init__(self, n, cut, a, b, seed, wiring, grain="rows"):
        self.wiring = tuple(map(index, wiring))
        if sorted(self.wiring) != [0, 1, 2, 3]:
            raise ValueError("expected a permutation of four keys")
        self.w = bench.prepare(n, cut, a, b, 0, seed, grain)
        self.cut = index(cut)
        self.turned = 0

    def _mirror(self):
        w = self.w
        bonds = w.b.reshape(w.height, w.width, 2)
        if bonds[self.cut - 1, :, 1].any():
            return
        for field in (w.z, w.ids, w.h, w.deg):
            lower = w.shape(field)[self.cut:]
            lower[:] = lower[:, ::-1].copy()
        # Rightward edges are indexed by their left endpoint. Leave the
        # unused final column intact, and reflect all downward edge columns.
        right = bonds[self.cut:, :-1, 0]
        down = bonds[self.cut:, :, 1]
        right[:] = right[:, ::-1].copy()
        down[:] = down[:, ::-1].copy()
        self.turned ^= 1

    def press(self, key, row, power):
        key, row, power = map(index, (key, row, power))
        w = self.w
        if not (0 <= key < 4 and 0 <= row < w.height and 1 <= power <= 24):
            raise ValueError("invalid key, row or power")
        op = self.wiring[key]
        if op == 0:
            self._mirror()
        elif op == 1:
            w.apply(row*w.width + np.arange(w.width), power)
        elif op == 2:
            w.apply(np.arange(w.size), 0, clamp=True)
        w.step(16)
        w.check()

    def sense(self):
        w = self.w
        touch = bisect_right((.06, .16, .25), bench.stiffness(w))
        return Signals(self.turned, int(w.h.any()), bench._lamp(w), touch)
