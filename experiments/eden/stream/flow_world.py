"""Independent islands sampled once per second, including time zero."""

import numpy as np


def _markov(rng, shape):
    """Start at equilibrium, then multiply by an independent sign each second."""
    steps = np.ones(shape, dtype=np.int8)
    steps[0] = 2 * rng.integers(2, size=shape[1:]) - 1
    steps[1:][rng.random(steps[1:].shape, dtype=np.float32) < .32] = -1
    np.cumprod(steps, axis=0, dtype=np.int8, out=steps)
    return steps


class World:
    """senses[t, island] holds rain, bell, light, wind, fireflies, spray,
    open door (+1 B, -1 A), and ripe fruit on the other tree (+1 present).

    source, delay (seconds), and sign have columns old door, new door, tree.
    at is the first second under the new rule in change. Jitter records the
    base delay, long records 24, and null retains the paired source index.

    SeedSequence(seed) spawns generators in order for rules, visible signals,
    observation noise, hidden signal and jitter. Pair modes with the same
    seed and island count. Extending duration preserves the observed prefix.
    """

    def __init__(self, seed, n, kind='change', duration=1024):
        if kind not in ('change', 'stable', 'null', 'long', 'xor', 'jitter'):
            raise ValueError(f'Unknown world kind {kind!r}')
        if n < 1 or duration < 0:
            raise ValueError('Require at least one island and nonnegative duration')
        rules, visible, noise, hidden, jitter = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
        )
        pool = np.broadcast_to(np.arange(6), (n, 6))
        self.source = rules.permuted(pool, axis=1)[:, :3]
        self.delay = rules.integers(3, 16, (n, 3))
        self.sign = 2 * rules.integers(2, size=(n, 3)) - 1
        self.at = rules.integers(432, 593, n)
        if kind == 'long':
            self.delay[:, 0] = 24

        # History starts at -24 so every lookup, including t=0, has a source.
        start = 24
        length = duration + 1
        signals = _markov(visible, (start + length, n, 6))
        time = np.arange(start, start + length)[:, None]
        island = np.arange(n)

        def read(column, delay):
            return signals[time - delay, island, self.source[:, column]]

        lag = self.delay[:, 0]
        if kind == 'jitter':
            lag = lag + jitter.integers(-1, 2, size=(length, n))
        if kind == 'null':
            door = _markov(hidden, (start + length, n))[time - lag, island]
        else:
            door = read(0, lag)
        if kind == 'xor':
            door *= read(1, lag)
        door *= self.sign[:, 0]
        if kind == 'change':
            new = read(1, self.delay[:, 1])
            new *= self.sign[:, 1]
            np.copyto(door, new, where=time - start >= self.at)

        self.senses = np.empty((length, n, 8), dtype=np.int8)
        self.senses[:, :, :6] = signals[start:]
        self.senses[:, :, 6] = door
        self.senses[:, :, 7] = read(2, self.delay[:, 2]) * self.sign[:, 2]
        outputs = self.senses[:, :, 6:]
        outputs[noise.random(outputs.shape, dtype=np.float32) < .03] *= -1
