"""Eden 001-A. A batch dimension represents independent, non-resetting lives."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    delay: int = 3
    grace: int = 0
    initial: float = 60
    nutrition: float = 10
    early_cost: float = 0.5
    cost: float = 1
    immediate_steps: int = 0
    jitter: int = 0

    def __post_init__(self):
        if min(self.delay, self.grace, self.immediate_steps) < 0 or not 0 < self.initial <= 160:
            raise ValueError("Invalid delay, grace, or initial energy")
        if min(self.early_cost, self.cost) <= 0 or self.nutrition < 0:
            raise ValueError("Invalid metabolism or nutrition")
        if not 0 <= self.jitter <= self.delay:
            raise ValueError("Jitter must keep delays non-negative")


class Eden:
    """Two distinct objects are always within reach. No action masking.

    Actions 0,1 pick an object if empty, 2 swallow, 3 release, 4 wait.
    Internally hand = -1, 0, 1. Delay 0 delivers in the ingestion step.
    A life ends at energy 0 after both metabolism and digestion for a step.
    """

    def __init__(self, config, food, timing=None):
        self.cfg = config
        self.food = np.array(food, dtype=np.int64, copy=True)
        if self.food.ndim != 1 or not np.isin(self.food, (0, 1)).all():
            raise ValueError("food must encode one of two options per world")
        n = len(self.food)
        self.t = 0
        self.energy = np.full(n, config.initial, dtype=np.float32)
        self.alive = np.ones(n, bool)
        self.hand = np.full(n, -1, dtype=np.int8)
        self.prev = np.full(n, -1, dtype=np.int8)
        self._stomach = np.zeros((config.delay + config.jitter + 1, n), dtype=np.int32)
        self._timing = timing
        if config.jitter and timing is None:
            raise ValueError("Supply an independent digestion RNG for jitter")
        self._idx = np.arange(n)
        self.delivered = np.zeros(n, bool)

    def obs(self):
        x = np.zeros((len(self.food), 9), np.float32)
        x[:, 0] = self.energy / 80 - 1
        x[self._idx, self.hand + 2] = 1
        if self.t:
            x[self._idx, 4 + self.prev] = 1
        return x

    def step(self, actions):
        a = np.asarray(actions)
        if a.shape != self.hand.shape or a.dtype.kind not in "iu" or ((a < 0) | (a > 4)).any():
            raise ValueError("Expected one integer action 0..4 per world")
        c = self.cfg
        pick = self.alive & (self.hand < 0) & (a < 2)
        eat = self.alive & (a == 2) & (self.hand == self.food)
        self.hand[pick] = a[pick]
        self.hand[self.alive & ((a == 2) | (a == 3))] = -1
        self.prev[self.alive] = a[self.alive]

        size = len(self._stomach)
        if c.jitter and self.t >= c.immediate_steps:
            delay = self._timing.integers(c.delay-c.jitter, c.delay+c.jitter+1, size=len(a))
            self._stomach[(self.t + delay) % size, self._idx] += eat
        else:
            delay = 0 if self.t < c.immediate_steps else c.delay
            self._stomach[(self.t + delay) % size] += eat
        # Multiple previous swallows can now finish digesting simultaneously.
        portions = self._stomach[self.t % size] * self.alive
        self._stomach[self.t % size].fill(0)
        self.delivered = portions > 0
        cost = c.early_cost if self.t < c.grace else c.cost
        before = np.abs(self.energy - 80)
        self.energy += portions * c.nutrition - self.alive * cost
        np.clip(self.energy, 0, 160, out=self.energy)
        self.alive &= self.energy > 0
        self.t += 1
        return (before - np.abs(self.energy - 80)) / 10
