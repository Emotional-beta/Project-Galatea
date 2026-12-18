"""Independent online Expected SARSA(lambda) with accumulating traces."""

import numpy as np


class Tabular:
    alpha = 0.03
    gamma = 0.95
    lam = 0.97
    epsilon = 0.4

    def __init__(self, n: int):
        self.q = np.zeros((n, 6, 5), dtype=np.float32)
        self.trace = np.zeros_like(self.q)
        self._state = np.zeros(n, dtype=np.intp)
        self._live = np.ones(n, dtype=bool)

    @staticmethod
    def _encode(obs):
        # Share experience within each sign of the energy deviation and hand
        # state. Pool across previous actions to keep the table small.
        return obs[:, 1:4].argmax(axis=1) + 3 * (obs[:, 0] >= 0)

    def _policy(self, values):
        greedy = values == values.max(axis=1, keepdims=True)
        ties = greedy.sum(axis=1, keepdims=True, dtype=np.float32)
        return (1 - self.epsilon) * (greedy / ties) + self.epsilon / 5

    def probe(self, obs):
        return self._policy(self.q[np.arange(len(obs)), self._encode(obs)])

    def probs(self, obs):
        np.copyto(self._state, self._encode(obs), where=self._live)
        return self._policy(self.q[np.arange(len(obs)), self._state])

    def update(self, actions, rewards, next_obs, alive):
        # Include each terminal transition once, without bootstrapping.
        rows = np.flatnonzero(self._live)
        idx = rows, self._state[rows], actions[rows]
        values = self.q[rows, self._encode(next_obs[rows])]
        expected = (self._policy(values) * values).sum(axis=1)
        delta = rewards[rows] + self.gamma * alive[rows] * expected - self.q[idx]
        self.trace[rows] *= self.gamma * self.lam
        self.trace[idx] += 1
        self.q[rows] += (self.alpha * delta[:, None, None]) * self.trace[rows]
        self._live &= alive
