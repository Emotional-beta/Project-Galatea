"""Eden 001-A controls using the full continuous observation."""
from collections import deque

import numpy as np


class Continuous:
    """Independent Elman networks with Expected Sarsa and accumulating traces.

    Approximate the current Q gradient through at most three transitions,
    using the hidden activations as experienced and today's recurrent matrix
    throughout the backward pass. The older boundary state is detached.
    Eligibility traces decay separately and can carry credit farther back.
    """

    def __init__(self, n, rng, recurrent=True, *, width=16, alpha=0.01,
                 gamma=0.95, lam=0.97, epsilon=0.4, scale=0.001):
        self.recurrent = recurrent
        self.alpha, self.gamma = alpha, gamma
        self.decay, self.epsilon = gamma * lam, epsilon
        # Identical draws for both controls. The ablation never uses or trains r.
        self.w = rng.normal(0, 1 / width**0.5, (n, width, 9)).astype(np.float32)
        self.u = rng.normal(0, scale, (n, 5, width)).astype(np.float32)
        self.r = rng.normal(0, 1 / width**0.5, (n, width, width)).astype(np.float32)
        self.tw = np.zeros_like(self.w)
        self.tu = np.zeros_like(self.u)
        if recurrent:
            self.tr = np.zeros_like(self.r)
        self.h = np.zeros((n, width), np.float32)
        self.history = deque(maxlen=3 if recurrent else 1)
        self.rows = np.arange(n)
        self.live = np.ones(n, bool)

    def _forward(self, obs):
        z = np.einsum("nij,nj->ni", self.w, obs)
        if self.recurrent:
            z += np.einsum("nij,nj->ni", self.r, self.h)
        hidden = np.tanh(z)
        q = np.einsum("nij,nj->ni", self.u, hidden)
        greedy = q == q.max(axis=1, keepdims=True)
        p = greedy / greedy.sum(axis=1, keepdims=True, dtype=np.float32)
        return hidden, q, p * (1 - self.epsilon) + self.epsilon / 5

    def probe(self, obs):
        return self._forward(obs)[-1]

    def probs(self, obs):
        hidden, self.q, policy = self._forward(obs)
        previous = self.h
        self.h = np.where(self.live[:, None], hidden, previous)
        self.history.append((obs.copy(), previous, self.h))
        return policy

    def update(self, actions, rewards, next_obs, alive):
        if not self.alpha or not self.live.any():
            self.live &= alive
            return
        _, q, p = self._forward(next_obs)
        delta = rewards + self.gamma * alive * (p * q).sum(1) - self.q[self.rows, actions]
        decay = np.where(self.live, np.float32(self.decay), np.float32(1))[:, None, None]
        self.tw *= decay
        self.tu *= decay
        if self.recurrent:
            self.tr *= decay
        self.tu[self.rows, actions] += self.live[:, None] * self.h
        grad = self.live[:, None] * self.u[self.rows, actions]
        for i, (x, previous, hidden) in enumerate(reversed(self.history)):
            if i:
                grad = np.einsum("nij,ni->nj", self.r, grad)
            grad *= 1 - hidden**2
            self.tw += grad[:, :, None] * x[:, None, :]
            if self.recurrent:
                self.tr += grad[:, :, None] * previous[:, None, :]

        d = (self.alpha * delta * self.live)[:, None, None]
        self.w += d * self.tw
        self.u += d * self.tu
        if self.recurrent:
            self.r += d * self.tr
        self.live &= alive
