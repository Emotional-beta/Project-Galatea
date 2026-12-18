import unittest

import numpy as np

from env import Config, Eden
from neural import Neural
from online import Online
from run import Trial, simulate


class WorldTests(unittest.TestCase):
    def test_hidden_mapping_and_automatic_digestion(self):
        e = Eden(Config(delay=3), [0, 1])
        np.testing.assert_array_equal(e.obs()[0], [-0.25, 1, 0, 0, 0, 0, 0, 0, 0])
        for a in [0, 2, 0, 2]:
            r = e.step([a, a])
            np.testing.assert_array_equal(e.obs()[0], e.obs()[1])
            np.testing.assert_allclose(r, [-0.1, -0.1])
        for expected in ([65, 55], [64, 54], [73, 53]):
            e.step([4, 4])
            np.testing.assert_array_equal(e.energy, expected)

    def test_terminal_boundary_and_no_revival(self):
        e = Eden(Config(delay=3, initial=5), [0, 0])
        for actions in [[0, 4], [2, 0], [4, 2], [4, 4], [4, 4]]:
            e.step(actions)
        np.testing.assert_array_equal(e.energy, [10, 0])
        self.assertEqual(e.alive.tolist(), [True, False])
        old = e.obs()[1].copy()
        for a in (0, 2, 0, 2, 1, 2, 3):
            self.assertEqual(e.step([4, a])[1], 0)
            np.testing.assert_array_equal(e.obs()[1], old)
            self.assertFalse(e.alive[1])

    def test_grace_and_early_digestion_boundary(self):
        e = Eden(Config(delay=3, grace=2, immediate_steps=2), [1])
        values = []
        for a in (1, 2, 1, 2, 4, 4, 4):
            e.step([a])
            values.append(e.energy.item())
        self.assertEqual(values, [59.5, 69, 68, 67, 66, 65, 74])

    def test_instant_food_never_counted_twice_when_delay_starts(self):
        e = Eden(Config(delay=3, immediate_steps=8), [0])
        for a in (0, 2, 0, 2, 0, 2, 0, 2):
            e.step([a])
        self.assertEqual(e.energy.item(), 92)
        for step in range(1, 9):
            e.step([4])
            self.assertFalse(e.delivered.item())
            self.assertEqual(e.energy.item(), 92-step)

    def test_ineffective_actions_cost_time(self):
        e = Eden(Config(delay=0), [1])
        for a in (2, 0, 1, 2, 1, 3):
            e.step([a])
        self.assertEqual(e.energy.item(), 54)
        self.assertEqual(e.hand.item(), -1)

    def test_reward_depends_on_body(self):
        for initial, expected in [(20, 0.9), (100, -0.9)]:
            e = Eden(Config(initial=initial, delay=0), [0])
            e.step([0])
            self.assertAlmostEqual(e.step([2]).item(), expected)

    def test_two_portions_at_the_same_time(self):
        class Timing:
            def integers(self, *args, size):
                return np.array([2 if e.t == 1 else 0])

        e = Eden(Config(delay=1, jitter=1), [0], Timing())
        for a in (0, 2, 0, 2):
            e.step([a])
        self.assertEqual(e.energy.item(), 76)
        for _ in range(3):
            e.step([4])
        self.assertEqual(e.energy.item(), 73)


class PolicyTests(unittest.TestCase):
    def test_one_online_sarsa_update(self):
        agent = Neural(1, np.random.default_rng(99))
        e = Eden(Config(), [0])
        p = agent.probs(e.obs())
        self.assertAlmostEqual(float(p.sum()), 1, places=6)
        w, u = agent.w.copy(), agent.u.copy()
        h = np.tanh(w[0, 0])
        value = h @ u[0, 0]
        r = e.step([0])
        next_p = agent.probe(e.obs())[0]
        expected = next_p @ (u[0] @ np.tanh(w[0, 1]))
        delta = r[0] + 0.95 * expected - value
        agent.update(np.array([0]), r, e.obs(), e.alive)
        np.testing.assert_allclose(agent.u[0, 0], u[0, 0] + agent.alpha * delta * h, atol=1e-7)
        np.testing.assert_allclose(agent.w[0, 0], w[0, 0] + agent.alpha * delta * (1-h*h)*u[0, 0])
        np.testing.assert_array_equal(agent.w[0, 1:], w[0, 1:])

    def test_other_lives_do_not_influence_agent(self):
        for model in (Neural, Online):
            agents = [model(2, np.random.default_rng(34)) for _ in range(2)]
            envs = [Eden(Config(initial=6), [0, j]) for j in (0, 1)]
            for t in range(15):
                p = []
                for j, (agent, env) in enumerate(zip(agents, envs)):
                    if j:
                        agent.probe(np.zeros_like(env.obs()))
                    p.append(agent.probs(env.obs()))
                    actions = np.array([2*(t%2), 2*(t%2) if not j else 4])
                    reward = env.step(actions)
                    agent.update(actions, reward, env.obs(), env.alive)
                np.testing.assert_array_equal(p[0][0], p[1][0])
                if t == 5:
                    frozen = [v[1].copy() for v in (agent.w, agent.u, agent.tw, agent.tu)]
            for before, v in zip(frozen, (agent.w, agent.u, agent.tw, agent.tu)):
                np.testing.assert_array_equal(before, v[1])

    def test_paired_replay_and_first_feedback(self):
        trial = Trial("B", grace=120)
        data, curve, log = simulate(trial, 32, 798, example=4)
        repeat, _, _ = simulate(trial, 32, 798)
        frozen, _, _ = simulate(Trial("frozen", grace=120), 32, 798)
        for key in data:
            np.testing.assert_array_equal(data[key], repeat[key])
        np.testing.assert_array_equal(data["pref_0"], frozen["pref_0"])
        np.testing.assert_array_equal(frozen["pref_0"], frozen["pref_119"])
        self.assertEqual(curve[-1]["live"], data["survived"].sum())
        self.assertEqual(len(log), data["death"][4] or 512)
        first = data["first_gain"] > 0
        np.testing.assert_array_equal(data["first_gain"][first], data["first_good"][first] + 3)

    def test_nonselective_survival(self):
        data, _, _ = simulate(Trial("clock", delay=8), 32, 713)
        self.assertTrue(data["survived"].all())
        self.assertFalse(data["selective"].any())

    def test_swap_and_mirror(self):
        args = dict(model="B", grace=120)
        base, _, log = simulate(Trial(**args), 16, 541, example=0)
        rev, _, other = simulate(Trial(**args, mirror=True), 16, 541, example=0)
        np.testing.assert_array_equal(base["first_swallow"], rev["first_swallow"])
        np.testing.assert_array_equal(base["pref_0"], -rev["pref_0"])
        k = base["first_swallow"][0] + 3
        self.assertGreater(k, 3)
        self.assertEqual([r["action"] for r in log[:k]], [r["action"] for r in other[:k]])
        self.assertEqual(abs(log[k-1]["energy_after"] - other[k-1]["energy_after"]), 10)
        _, _, changed = simulate(Trial(**args, flip=256), 16, 541, example=0)
        self.assertEqual(changed[:256], log[:256])
        self.assertEqual(changed[256]["food"], 1-log[256]["food"])


if __name__ == "__main__":
    unittest.main()
