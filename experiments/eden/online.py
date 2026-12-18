"""Cold-start B: independent online actor-critics, no replay or shared gradients."""
import numpy as np


class Online:
    """Tanh policy and linear critic, with accumulating eligibility traces.

    Input is the current observation and a constant. Sampling adds a uniform
    component. The score includes its derivative via the mixture ratio.
    """

    def __init__(self, n, rng, *, width=16, alpha=0.08, beta=0.04,
                 gamma=0.97, lam=0.9, epsilon=0.1):
        self.alpha, self.beta = alpha, beta
        self.gamma, self.decay = gamma, gamma * lam
        self.epsilon = epsilon
        self.w = rng.normal(0, 0.35, (n, 10, width)).astype(np.float32)
        self.u = rng.normal(0, 0.16, (n, width + 1, 5)).astype(np.float32)
        self.v = rng.normal(0, 0.03, (n, 10)).astype(np.float32)
        self.tw, self.tu, self.tv = map(np.zeros_like, (self.w, self.u, self.v))
        self.live = np.ones(n, bool)
        self.rows = np.arange(n)

    @staticmethod
    def _bias(x):
        return np.concatenate((x, np.ones((len(x), 1), np.float32)), axis=1)

    def _forward(self, obs):
        x = self._bias(obs)
        h = self._bias(np.tanh(np.einsum('ni,nij->nj', x, self.w)))
        logits = np.einsum('ni,nij->nj', h, self.u)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return x, h, p, p * (1 - self.epsilon) + self.epsilon / 5

    def probe(self, obs):
        return self._forward(obs)[-1]

    def probs(self, obs):
        self.x, self.h, self.p, prob = self._forward(obs)
        return prob

    def update(self, actions, rewards, next_obs, alive):
        if not self.alpha:
            return
        # Online TD error, excluding any bootstrap on a terminal transition.
        expected = np.einsum('ni,ni->n', self.v, self._bias(next_obs))
        delta = rewards + self.gamma * expected * alive - np.einsum('ni,ni->n', self.v, self.x)
        delta *= self.live
        score = -self.p
        score[self.rows, actions] += 1
        base = (1 - self.epsilon) * self.p[self.rows, actions]
        score *= (base / (base + self.epsilon / 5))[:, None]
        dh = np.einsum('nij,nj->ni', self.u[:, :-1], score) * (1 - self.h[:, :-1] ** 2)
        # Accumulating traces per life. No individual sees the batch mean.
        decay = np.where(self.live, np.float32(self.decay), np.float32(1))
        self.tw *= decay[:, None, None]
        self.tu *= decay[:, None, None]
        self.tv *= decay[:, None]
        self.tw += self.x[:, :, None] * (dh * self.live[:, None])[:, None, :]
        self.tu += self.h[:, :, None] * (score * self.live[:, None])[:, None, :]
        self.tv += self.x * self.live[:, None]
        d = (self.alpha * delta)[:, None, None]
        self.w += d * self.tw
        self.u += d * self.tu
        self.v += (self.beta * delta)[:, None] * self.tv
        self.live &= alive
