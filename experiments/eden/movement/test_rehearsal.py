import unittest

import numpy as np

from rehearsal import Rehearsal, Spatial, milestones


def obs(bearings, hand=0):
    x = np.zeros((len(bearings), 18), np.float32)
    x[:, 0] = -0.25
    x[:, 1+hand] = 1
    x[np.arange(len(x)), 4+np.array(bearings)] = 1
    return x


class RehearsalTest(unittest.TestCase):
    def test_same_possible_actions_and_no_birth_preference(self):
        for support in ("both", "focus", "relative"):
            agent = Rehearsal(support, 5, None)
            spatial = Spatial(5, np.random.default_rng(2), support)
            spatial.u.fill(0)
            for hand in range(3):
                x = obs(range(5), hand)
                for sign in (-1, 1):
                    x[:, 0] = sign * 0.25
                    np.testing.assert_allclose(agent.probe(x), spatial.probe(x), atol=1e-7)

    def test_relative_reuse_read_only_probe_and_terminal(self):
        agent = Rehearsal("both", 4, None, timing="immediate")
        x = obs([1, 2, 3, 4])
        agent.probs(x)
        agent.probe(x[::-1])
        agent.q[:, 0, 0] = 2
        alive = np.array([True, False, True, False])
        agent.update(np.arange(5, 9), np.ones(4), obs([0]*4), alive)
        np.testing.assert_allclose(agent.q[:, 6, 5], agent.alpha*(1+alive*2*agent.gamma))
        np.testing.assert_array_equal(agent.probe(x)[:, 5:].diagonal(), np.zeros(4))
        frozen = agent.q[~alive].copy()
        for _ in range(9):
            agent.probs(x)
            agent.update(np.full(4, 4), -np.ones(4), x, alive)
        np.testing.assert_array_equal(agent.q[~alive], frozen)

    def test_delay_control_and_independent_rewards(self):
        x = obs([1, 1])
        for timing, lag, expected in [("aligned", 2, [4, -3]), ("aligned", 3, [8, -4]),
                                      ("aligned", 4, [16, -5]), ("paused", 3, [1, -1])]:
            agent = Rehearsal("both", 2, None, timing=timing, lag=lag)
            for t in range(lag+1):
                np.testing.assert_array_equal(agent.q[:, 6, 5], np.zeros(2))
                agent.probs(x)
                agent.update(np.full(2, 5), np.array([2**t, -1-t]), x, np.ones(2, bool))
            np.testing.assert_allclose(agent.q[:, 6, 5], np.array(expected)*agent.alpha)

    def test_reverse_replay_propagates_to_earlier_transitions(self):
        for replay in (0, 6):
            agent = Rehearsal("both", 1, None, timing="immediate", replay=replay)
            path = [obs([1]), obs([0]), obs([0], 1), obs([1])]
            for t, a in enumerate([5, 0, 2]):
                agent.probs(path[t])
                agent.update(np.array([a]), np.array([float(t == 2)]), path[t+1], np.ones(1, bool))
            expected = agent.alpha**3 * agent.gamma**2 if replay else 0
            self.assertAlmostEqual(agent.q[0, 6, 5], expected)

    def test_matched_update_counts_and_order(self):
        for order, expected in [("reverse", [7, 6, 5, 4, 3, 2, 1]),
                                ("forward", [7, 1, 2, 3, 4, 5, 6]),
                                ("current", [7]*7)]:
            agent = Rehearsal("relative", 1, None, order=order)
            x = obs([1])
            for t in range(11):
                calls = []
                agent._backup = lambda s, a, *rest: calls.append(int(a[0]))
                agent.probs(x)
                agent.update(np.array([t % 9]), np.array([0.0]), x, np.ones(1, bool))
                self.assertEqual(len(calls), min(7, max(0, t-2)))
            self.assertEqual(calls, expected)

    def test_half_of_births_includes_failures(self):
        result = milestones(dict(first=np.array([0, 2, 60, 61]), second=np.array([0, 3, 0, 0]),
                                 third=np.zeros(4)))
        self.assertEqual(result["first_half"], 60)
        self.assertEqual(result["first_60"], 2)
        self.assertIsNone(result["second_half"])


if __name__ == "__main__":
    unittest.main()
