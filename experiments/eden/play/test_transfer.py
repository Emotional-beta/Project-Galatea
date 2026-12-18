import unittest
from copy import deepcopy

from transfer import Policy, free, np, response, toys, train


class TransferTests(unittest.TestCase):
    def test_devices(self):
        order, mapping = toys(256, 12301)
        np.testing.assert_array_equal(np.sort(order, axis=1), np.tile(np.arange(3), (256, 1)))
        np.testing.assert_array_equal((mapping == -1).sum(1), np.full(256, 8))
        self.assertEqual(len(np.unique(order, axis=0)), 6)
        np.testing.assert_array_equal(response(np.arange(3), -1, .2), [1, -1, 1])
        np.testing.assert_array_equal(response(np.arange(3), 1, .8), [1, 1, -1])

    def test_personal_memory(self):
        agent = Policy(2)
        agent.observe(0, 1, 12, -1, 1)
        agent.observe(0, 1, 10, -1, -1)
        self.assertEqual(agent.predict(0, 1, 12), -1)
        self.assertEqual(agent.predict(0, 1, 10), 1)
        self.assertEqual(agent.predict(1, 1, 12), 0)
        self.assertEqual(agent.predict(0, 0, 12), 0)

    def test_initial_equivalence_rest_and_feedback(self):
        agent = Policy(4)
        choices, cache = agent.choose(np.array([.1, .3, .6, .9]))
        np.testing.assert_array_equal(choices, np.arange(4))
        agent.update(cache, np.array([1, 0, 0]))
        self.assertGreater(agent.weights[0, 0], 0)
        self.assertFalse(agent.weights[1:].any())

    def test_free_play(self):
        seed, n = 12301, 24
        agent, _ = train(n, seed, True)
        self.assertFalse(agent.count.any())
        order, mapping = toys(n, seed)
        zero = deepcopy(agent)
        initial = agent.weights.copy()
        free(agent, order, mapping, seed, (48,), False, False)
        free(zero, order, mapping, seed, (48,), True, False)
        np.testing.assert_array_equal(agent.weights, initial)
        self.assertFalse(np.array_equal(zero.weights, initial))
        self.assertGreater(agent.count.sum(), 0)
        swap = np.array([0, 2, 1])[order]
        same = free(deepcopy(agent), order, mapping, seed, (1,), False, True)[0]
        changed = free(agent, swap, mapping, seed, (1,), False, True)[0]
        self.assertEqual(same["complex"], changed["random"])
        self.assertEqual(same["random"], changed["complex"])
        self.assertEqual(same["rest"], changed["rest"])


if __name__ == "__main__":
    unittest.main()
