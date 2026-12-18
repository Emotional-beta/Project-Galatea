import io
import unittest

import numpy as np
import torch

from ac_move import MoveAC, MovePolicy


class MoveACTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            self.checkpoint = io.BytesIO()
            torch.save(MovePolicy().state_dict(), self.checkpoint)
        self.obs = np.zeros((2, 18), np.float32)
        self.obs[:, 0] = -0.25
        self.obs[:, 1] = 1
        self.obs[0, 5] = self.obs[1, 8] = 1

    def agent(self, n, plastic):
        self.checkpoint.seek(0)
        return MoveAC(n, plastic, self.checkpoint)

    def test_birth_probe_and_learning(self):
        a, c = self.agent(2, False), self.agent(2, True)
        before = [p.clone() for p in a.net.parameters()]
        for agent in (a, c):
            agent.probe(self.obs[::-1].copy())
            self.assertEqual(agent.h.count_nonzero(), 0)
            p = agent.probe(self.obs)
            self.assertEqual(p.shape, (2, 9))
            self.assertEqual(p.dtype, np.float32)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(p, agent.probs(self.obs))
            agent.update(np.array([5, 8]), np.array([1, -1], np.float32),
                         self.obs, np.ones(2, bool))
            for old, current in zip(before, agent.net.parameters()):
                self.assertTrue(torch.equal(old, current))
        self.assertTrue(torch.equal(a.p, c.p))
        self.assertTrue(torch.equal(a.h, c.h))
        self.assertFalse(np.allclose(a.probe(self.obs), c.probe(self.obs)))

    def test_independent_lives_and_death(self):
        pair, single = self.agent(2, True), self.agent(1, True)
        for t in range(9):
            outputs = []
            for n, agent in [(2, pair), (1, single)]:
                outputs.append(agent.probs(self.obs[:n])[0])
                agent.update(np.array([t, 8 - t])[:n], np.array([0.2, -1], np.float32)[:n],
                             self.obs[:n], np.array([True, t < 2])[:n])
            np.testing.assert_allclose(*outputs, atol=1e-6)
            if t == 2:
                frozen = [v[1].clone() for v in (pair.h, pair.trace, pair.residual, pair.last_reward)]
        for old, current in zip(frozen, (pair.h, pair.trace, pair.residual, pair.last_reward)):
            self.assertTrue(torch.equal(old, current[1]))
        torch.testing.assert_close(pair.residual[0], single.residual[0])


if __name__ == "__main__":
    unittest.main()
