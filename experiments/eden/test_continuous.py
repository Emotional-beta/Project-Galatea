import unittest

import numpy as np

from continuous import Continuous
from env import Config, Eden


class ContinuousTests(unittest.TestCase):
    def test_paired_draws_and_ablation(self):
        rnn, ff = [Continuous(2, np.random.default_rng(71), rec) for rec in (True, False)]
        obs = Eden(Config(), [0, 1]).obs()
        np.testing.assert_array_equal(rnn.probs(obs), ff.probs(obs))
        np.testing.assert_array_equal(rnn.q, ff.q)
        initial = ff.r.copy()
        for _ in range(2):
            for agent in (rnn, ff):
                agent.update(np.array([1, 2]), np.ones(2), obs, np.ones(2, bool))
                agent.probs(obs)
        np.testing.assert_array_equal(ff.r, initial)
        self.assertFalse(np.array_equal(rnn.r, initial))
        np.testing.assert_allclose(ff.h, np.tanh((ff.w @ obs[..., None])[..., 0]), atol=1e-7)

    def test_read_only_lookahead_expected_target_and_freeze(self):
        agent = Continuous(2, np.random.default_rng(42), scale=0.1)
        env = Eden(Config(), [0, 1])
        x = env.obs()
        a = np.array([2, 1])
        agent.probs(x)
        h, q, u = agent.h.copy(), agent.q.copy(), agent.u.copy()
        env.step(a)
        y = env.obs()
        p = agent.probe(y)
        next_h = np.tanh((agent.w @ y[..., None] + agent.r @ h[..., None])[..., 0])
        next_q = (u @ next_h[..., None])[..., 0]
        live = np.array([True, False])
        delta = 1 + live * agent.gamma * (p * next_q).sum(1) - q[agent.rows, a]
        agent.update(a, np.ones(2), y, live)
        np.testing.assert_array_equal(agent.h, h)
        self.assertEqual(len(agent.history), 1)
        u[agent.rows, a] += agent.alpha * delta[:, None] * h
        np.testing.assert_allclose(agent.u, u, atol=1e-7)
        frozen = {k: getattr(agent, k)[1].copy() for k in ('h', 'w', 'r', 'u', 'tw', 'tr', 'tu')}
        agent.probs(y)
        agent.update(np.array([0, 0]), np.ones(2), x, live)
        for k, v in frozen.items():
            np.testing.assert_array_equal(getattr(agent, k)[1], v)
        np.testing.assert_allclose(agent.tu[0, 2], h[0] * agent.decay)

    def test_three_step_gradient_with_detached_boundary(self):
        rng = np.random.default_rng(9)
        agent = Continuous(1, rng, width=3, scale=0.3, lam=0)
        xs = rng.normal(size=(5, 1, 9)).astype(np.float32)
        for x in xs:
            agent.probs(x)
        self.assertEqual(len(agent.history), 3)
        boundary = agent.history[0][1][0].copy()
        w, r, u = (m[0].astype(float) for m in (agent.w, agent.r, agent.u))
        agent.update(np.array([1]), np.ones(1), xs[0], np.ones(1, bool))

        def value():
            h = boundary
            for x in xs[-3:, 0]:
                h = np.tanh(w @ x + r @ h)
            return u[1] @ h

        for m, trace in ((w, agent.tw), (r, agent.tr), (u, agent.tu)):
            grad = np.empty_like(m)
            for ij in np.ndindex(m.shape):
                old = m[ij]
                m[ij] = old + 1e-5
                hi = value()
                m[ij] = old - 1e-5
                grad[ij] = (hi - value()) / 2e-5
                m[ij] = old
            np.testing.assert_allclose(trace[0], grad, atol=2e-7)


if __name__ == "__main__":
    unittest.main()
