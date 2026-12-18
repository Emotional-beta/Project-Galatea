import unittest

import numpy as np

from env import Config, Eden
from tabular import Tabular


class TabularTests(unittest.TestCase):
    def test_probe_does_not_change_pending_update(self):
        agent = Tabular(2)
        world = Eden(Config(), [0, 1])
        obs = world.obs()
        probs = agent.probs(obs)
        self.assertEqual(probs.dtype, np.float32)
        np.testing.assert_allclose(probs, np.full((2, 5), 0.2))
        actions = np.array([0, 0])
        world.step(actions)
        agent.probe(world.obs())
        agent.update(actions, np.array([1, 0]), world.obs(), world.alive)
        # Reward for life 0 belongs to the original empty-hand observation.
        np.testing.assert_allclose(agent.probe(world.obs()), probs)
        np.testing.assert_allclose(agent.probe(obs)[1], probs[1])
        self.assertGreater(agent.probe(obs)[0, 0], 0.2)

    def test_expected_target_trace_and_terminal_freeze(self):
        agent = Tabular(2)
        obs = Eden(Config(), [0, 1]).obs()
        agent.q[:, 0, 0] = 1
        p = agent.probs(obs)[:, 0]
        np.testing.assert_allclose(p, 1 - agent.epsilon + agent.epsilon / 5)
        live = np.array([True, False])
        agent.update(np.array([1, 1]), np.ones(2), obs, live)
        first = agent.alpha * (1 + agent.gamma * p[0])
        np.testing.assert_allclose(agent.q[:, 0, 1], [first, agent.alpha])
        frozen = {k: v[1].copy() for k, v in vars(agent).items()}
        obs[:, 0] = 0.5
        agent.probs(obs)
        agent.update(np.array([2, 2]), np.array([1, 0]), obs, live)
        self.assertAlmostEqual(agent.q[0, 0, 1], first + agent.alpha * agent.gamma * agent.lam)
        for name, value in frozen.items():
            np.testing.assert_array_equal(getattr(agent, name)[1], value)


if __name__ == "__main__":
    unittest.main()
