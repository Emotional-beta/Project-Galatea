"""001-B, one second per decision on a 5 x 5 ground plane."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import body_config
from env import Eden


DX = np.array([0, 0, 0, 0, 0, -1, 1, 0, 0])
DY = np.array([0, 0, 0, 0, 0, 0, 0, -1, 1])


class World(Eden):
    def __init__(self, food, seed, mode="moving", **options):
        timing = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        super().__init__(body_config(**options), food, timing)
        if mode not in ("fixed", "moving", "gradual", "home", "stationary"):
            raise ValueError(mode)
        self.mode = mode
        self.x = np.full(len(food), 2)
        self.y = self.x.copy()
        self.fx, self.fy = self.x.copy(), self.y.copy()
        self.rng = np.random.default_rng(seed)
        if mode in ("fixed", "moving"):
            self._scatter(self.alive)

    def _scatter(self, mask):
        # Select a uniformly random in-bounds neighbour per world, even at edges.
        allowed = np.stack((self.x > 0, self.x < 4, self.y > 0, self.y < 4), axis=1)
        rank = self.rng.random(len(mask)) * allowed.sum(1)
        side = (allowed.cumsum(1) <= rank[:, None]).sum(1) + 5
        self.fx[mask] = (self.x + DX[side])[mask]
        self.fy[mask] = (self.y + DY[side])[mask]

    def obs(self):
        # A coarse visible bearing. At diagonal offsets use the larger axis.
        dx, dy = self.fx - self.x, self.fy - self.y
        direction = np.where(abs(dx) >= abs(dy), 1 + (dx > 0), 3 + (dy > 0))
        direction[(dx == 0) & (dy == 0)] = 0
        obs = np.zeros((len(self.x), 18), np.float32)
        obs[:, 0] = self.energy / 80 - 1
        obs[self._idx, self.hand + 2] = 1
        obs[self._idx, 4 + direction] = 1
        if self.t:
            obs[self._idx, 9 + self.prev] = 1
        return obs

    def step(self, actions):
        a = np.asarray(actions)
        if a.shape != self.x.shape or a.dtype.kind not in "iu" or ((a < 0) | (a > 8)).any():
            raise ValueError("Expected one integer action 0..8 per world")
        live = self.alive.copy()
        contact = (self.x == self.fx) & (self.y == self.fy)
        self.picked = live & contact & (self.hand < 0) & (a < 2)
        self.swallowed = live & (self.hand >= 0) & (a == 2)
        self.good = self.swallowed & (self.hand == self.food)
        if self.mode != "stationary":
            self.x = (self.x + live * DX[a]).clip(0, 4)
            self.y = (self.y + live * DY[a]).clip(0, 4)
        # Move or out-of-reach grab costs the same metabolic time as waiting.
        motor = np.where((a > 4) | ((a < 2) & ~contact), 4, a)
        reward = super().step(motor)
        self.prev[live] = a[live]
        if self.mode == "moving" or (self.mode == "gradual" and self.t > 60):
            self._scatter(self.swallowed)
        elif self.mode != "fixed":
            self.fx[self.swallowed] = self.x[self.swallowed]
            self.fy[self.swallowed] = self.y[self.swallowed]
        return reward
