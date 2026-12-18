import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ac import AC, Policy
from env import Config, Eden


class ACTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.checkpoint = Path(cls.tmp.name) / "init.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            torch.save(Policy().state_dict(), cls.checkpoint)

    def test_initial_and_probe(self):
        a = AC(2, False, self.checkpoint)
        c = AC(2, True, self.checkpoint)
        env = Eden(Config(), [0, 1])
        obs = env.obs()
        for agent in (a, c):
            alternate = obs.copy()
            alternate[:, 0] = 0.5
            agent.probe(alternate)
            self.assertTrue(torch.equal(agent.h, torch.zeros_like(agent.h)))
            p = agent.probe(obs)
            self.assertEqual(p.shape, (2, 5))
            self.assertEqual(p.dtype, np.float32)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(p, agent.probs(obs))
        np.testing.assert_array_equal(a.p.numpy(), c.p.numpy())
        actions = np.array([0, 0], np.int64)
        reward = env.step(actions)
        for agent in (a, c):
            agent.update(actions, reward, env.obs(), env.alive)
        self.assertFalse(np.allclose(a.probe(env.obs()), c.probe(env.obs())))
        torch.testing.assert_close(a.h, c.h)

    def test_independent_rows_and_death(self):
        pair = AC(2, True, self.checkpoint)
        single = AC(1, True, self.checkpoint)
        config = Config(delay=0, initial=3)
        worlds = [(pair, Eden(config, [0, 1])), (single, Eden(config, [0]))]
        for t in range(8):
            outputs = []
            for agent, env in worlds:
                outputs.append(agent.probs(env.obs())[0])
                actions = np.full(len(env.alive), 2 if t % 2 else 0, dtype=np.int64)
                reward = env.step(actions)
                agent.update(actions, reward, env.obs(), env.alive)
            np.testing.assert_allclose(*outputs, atol=1e-6)
            if t == 2:
                self.assertEqual(pair.alive.tolist(), [True, False])
                frozen = [v[1].clone() for v in (pair.h, pair.trace, pair.residual)]
        for before, after in zip(frozen, (pair.h, pair.trace, pair.residual)):
            torch.testing.assert_close(before, after[1], atol=0, rtol=0)
        torch.testing.assert_close(pair.residual[0], single.residual[0])


if __name__ == "__main__":
    unittest.main()
