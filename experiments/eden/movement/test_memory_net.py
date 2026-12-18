import unittest
from functools import partial

import numpy as np

from memory_net import EventNet, MemoryNet, Rehearsal, run


def observation(n, hand=0, bearing=1):
    x = np.zeros((n, 18), np.float32)
    x[:, 0] = -0.25
    x[:, 1+hand] = 1
    x[:, 4+bearing] = 1
    return x


class MemoryNetTest(unittest.TestCase):
    def test_birth_policy_and_untried_priority(self):
        for name in ("both", "relative"):
            agent = MemoryNet(name, 3, np.random.default_rng(7))
            tabular = Rehearsal(name, 3, None)
            for hand in range(3):
                for bearing in range(5):
                    x = observation(3, hand, bearing)
                    np.testing.assert_allclose(agent.probe(x), tabular.probe(x))
            x = observation(3)
            agent.probs(x)
            agent.probe(observation(3, 1, 2))
            agent.update(np.full(3, 5), np.ones(3), x, np.ones(3, bool))
            np.testing.assert_array_equal(agent.probe(x)[:, 5], 0)

    def test_normalized_gradient_masks_bootstrap_and_stops_at_death(self):
        agent = MemoryNet("both", 2, np.random.default_rng(1), timing="immediate", replay=0)
        agent.w.fill(np.arctanh(0.5))
        agent.u.fill(0)
        agent.u[:, 0] = 20  # Disallowed when out of reach.
        agent.u[:, 5] = 0.25
        x = observation(2)
        agent.probs(x)
        alive = np.array([True, False])
        agent.update(np.array([5, 5]), np.ones(2), x, alive)
        grad = 0.75 * 0.25
        step = 0.25 * (1 + 0.95 * 2 * alive - 2) / (16 * (grad**2 + 0.5**2))
        np.testing.assert_allclose(agent.w[:, 6, 0], np.arctanh(0.5) + step * grad)
        np.testing.assert_allclose(agent.u[:, 5, 0], 0.25 + step * 0.5)
        frozen = agent.u[1].copy()
        agent.probs(x)
        agent.update(np.array([5, 5]), -np.ones(2), x, alive)
        np.testing.assert_array_equal(agent.u[1], frozen)

    def test_delay_and_replay(self):
        agents = [MemoryNet("both", 2, np.random.default_rng(4), replay=k) for k in (0, 6)]
        x = observation(2)
        for t in range(5):
            for agent in agents:
                if t == 0:
                    original = agent.u.copy()
                agent.probs(x)
                agent.update(np.full(2, 5), np.array([t, -t]), x, np.ones(2, bool))
                if t < 3:
                    np.testing.assert_array_equal(agent.u, original)
            if t == 3:
                np.testing.assert_array_equal(agents[0].u, agents[1].u)
        self.assertFalse(np.array_equal(agents[0].u, agents[1].u))

    def test_inferred_lags_and_reward_conservation(self):
        agent = EventNet("both", 2, np.random.default_rng(12), rule="history")
        x = observation(2)
        for t, actions in enumerate(([4, 5], [5, 4], [5, 5], [5, 5])):
            agent.probs(x)
            successor = x.copy()
            successor[:, 0] += 0.1 if t >= 2 else -0.01
            rewards = np.full(2, t+1.0)
            agent.update(np.array(actions), rewards, successor, np.ones(2, bool))
            np.testing.assert_array_equal(rewards, t+1.0)
            x = successor
        np.testing.assert_array_equal(agent.assignments[:, 0], [2, 1])
        paired = np.stack([transition[3] for transition in agent.pending])
        np.testing.assert_array_equal(paired[[0, 1], [0, 1]], [3, 3])
        np.testing.assert_array_equal(np.sort(paired, axis=0), [[1, 1], [2, 2], [3, 3], [4, 4]])

    def test_other_world_cannot_change_weights_or_credit(self):
        agents = [EventNet("both", 2, np.random.default_rng(12), rule="history")
                  for _ in range(2)]
        for t in range(20):
            for j, agent in enumerate(agents):
                x = observation(2)
                actions = np.array([4 if t % 4 == 0 else 5, 4+j])
                agent.probs(x)
                successor = x.copy()
                successor[:, 0] += np.array([0.1 if t % 5 == 2 else 0, 0.1*j])
                agent.update(actions, np.array([0.1*t, float(j)]), successor, np.ones(2, bool))
        for field in ("w", "u", "chosen", "hits", "count", "assignments"):
            left, right = [getattr(agent, field) for agent in agents]
            np.testing.assert_array_equal(left[0], right[0])
            self.assertFalse(np.array_equal(left[1], right[1]))

    def test_event_control_matches_paused_learning(self):
        def sample(factory):
            return run("both", "moving", 9, 32, 110, factory=factory)[0]
        control = sample(partial(MemoryNet, timing="paused", lag=6))
        events = sample(partial(EventNet, rule="none"))
        for key in control:
            np.testing.assert_array_equal(events[key], control[key])


if __name__ == "__main__":
    unittest.main()
