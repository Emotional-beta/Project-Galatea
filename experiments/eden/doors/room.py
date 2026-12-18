"""001-E. Independent rooms, each with two doors sharing one mechanism."""
import numpy as np


class Room:
    """Replay on a line. A is left for side=0, right for side=1. B is opposite.

    Let d be -1 for the chosen left door and +1 for the right door.
    Second 0 starts at x=0. At 1 reach x=d, at 2 operate the door there.
    On success enter x=2d at 3, take food at 4, swallow at 5, return to
    x=d at 6 and x=0 at 7, digest at 8. On failure return to x=0 at 3
    and wait through 8. Stop at the second energy reaches zero.
    """

    def __init__(self, seed, energy):
        self.energy = np.array(energy, dtype=np.float32, copy=True)
        n = len(self.energy)
        self.alive = self.energy > 0
        rng = np.random.default_rng([505, seed])
        self.side = rng.integers(2, size=n)
        self._mechanism = np.repeat(rng.integers(4, size=(n, 1)), 2, axis=1)
        self._rows = np.arange(n)
        self._practice(rng)

    def _operate(self, alt, action, can_open):
        mechanism = self._mechanism[self._rows, self.side ^ alt]
        return can_open & (action == mechanism)

    def _practice(self, rng):
        """Alternate A/B with upkeep covered. Repeat the first successful action."""
        n = len(self.energy)
        order = rng.permuted(np.tile(np.arange(4), (n, 1)), axis=1)
        self.trials = np.zeros(n, dtype=int)
        self.practice = np.empty((n, 6), dtype=bool)
        self.action = order[:, 0].copy()
        for i in range(6):
            if i < 4:
                searching = self.trials == 0
                self.action[searching] = order[searching, i]
            opened = self._operate(bool(i % 2), self.action, True)
            self.trials[opened & (self.trials == 0)] = i + 1
            self.practice[:, i] = opened
        self.practice_first = self.practice[:, 0]
        self.practice_last = self.practice[:, -1]

    def step(self, alt, can_open):
        """Choose B if alt, otherwise A. can_open describes that chosen door."""
        opened = self._operate(alt, self.action, can_open) & self.alive & (self.energy > 1)
        # Metabolism and digestion settle together on second 8, as in 001-D.
        delivered = opened & (self.energy > 7)
        self.energy += 10 * delivered - 8 * self.alive
        np.clip(self.energy, 0, 160, out=self.energy)
        self.alive &= self.energy > 0
        return opened
