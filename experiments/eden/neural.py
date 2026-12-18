"""Individual nonlinear action-value networks with one-pass TD traces."""
import numpy as np


class Neural:
    """Semi-gradient TD with an Expected Sarsa bootstrap and accumulating traces.

    A 6 x width matrix applied to a one-hot input is a row lookup. Train
    both this matrix and the readout. There is no cross-world averaging.
    """

    def __init__(self, n, rng, *, width=16, alpha=0.01, gamma=0.95, lam=0.97,
                 epsilon=0.4, scale=0.001):
        self.alpha, self.gamma = alpha, gamma
        self.decay, self.epsilon = gamma * lam, epsilon
        self.w = rng.normal(0, 1 / width**0.5, (n, 6, width)).astype(np.float32)
        self.u = rng.normal(0, scale, (n, 5, width)).astype(np.float32)
        self.tw = np.zeros_like(self.w)
        self.tu = np.zeros_like(self.u)
        self.rows = np.arange(n)
        self.live = np.ones(n, bool)

    def _forward(self, obs):
        state = obs[:, 1:4].argmax(1) + 3 * (obs[:, 0] >= 0)
        hidden = np.tanh(self.w[self.rows, state])
        q = np.einsum("nij,nj->ni", self.u, hidden)
        greedy = q == q.max(axis=1, keepdims=True)
        p = greedy / greedy.sum(axis=1, keepdims=True, dtype=np.float32)
        return state, hidden, q, p * (1 - self.epsilon) + self.epsilon / 5

    def probe(self, obs):
        return self._forward(obs)[-1]

    def probs(self, obs):
        self.s, self.h, self.q, policy = self._forward(obs)
        return policy

    def update(self, actions, rewards, next_obs, alive):
        if not self.alpha:
            return
        _, _, q, p = self._forward(next_obs)
        delta = rewards + self.gamma * (p * q).sum(1) * alive - self.q[self.rows, actions]
        grad = (1 - self.h**2) * self.u[self.rows, actions]
        decay = np.where(self.live, np.float32(self.decay), np.float32(1))
        self.tw *= decay[:, None, None]
        self.tu *= decay[:, None, None]
        self.tw[self.rows, self.s] += self.live[:, None] * grad
        self.tu[self.rows, actions] += self.live[:, None] * self.h
        d = (self.alpha * delta * self.live)[:, None, None]
        self.w += d * self.tw
        self.u += d * self.tu
        self.live &= alive
