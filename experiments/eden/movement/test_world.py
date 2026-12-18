import unittest
import numpy as np

from experiment import run, World, make, bearing_test
from world import DX, DY


class TestMovement(unittest.TestCase):
    def test_food_hidden_both_move_after_any_swallow(self):
        a, b = World([0], 13), World([1], 13)
        np.testing.assert_array_equal(a.obs(), b.obs())
        for env in (a, b):
            env.step([0])
            self.assertFalse(env.picked[0])
            action = env.obs()[0, 5:9].argmax()+5
            env.step([action])
            self.assertEqual(env.obs()[0, 4], 1)
            env.step([0])
            self.assertEqual(env.hand[0], 0)
            env.step([2])
            self.assertEqual(abs(env.x-env.fx)+abs(env.y-env.fy), 1)
            for _ in range(2):
                env.step([4])
                self.assertFalse(env.delivered[0])
        np.testing.assert_array_equal(a.obs(), b.obs())
        a.step([4])
        b.step([4])
        self.assertEqual(a.energy[0]-b.energy[0], 10)
        self.assertEqual(a.t, 7)

    def test_no_respawn_and_same_cost(self):
        env = World([0,1], 1)
        for t in range(90):
            env.step([5,4])
        self.assertFalse(env.alive.any())
        self.assertEqual(env.x[0], 0)
        env.step([6,6])
        np.testing.assert_array_equal(env.x, [0,2])
        self.assertFalse(env.alive.any())

    def test_boundary_bearing(self):
        env = World(np.zeros(625), 5)
        env.x, env.y, env.fx, env.fy = np.indices((5,5,5,5)).reshape(4,-1).copy()
        d = abs(env.x-env.fx)+abs(env.y-env.fy)
        b = env.obs()[:,4:9].argmax(1)
        step = b+4
        new_d = abs(env.x+DX[step]-env.fx)+abs(env.y+DY[step]-env.fy)
        np.testing.assert_array_equal(new_d, np.maximum(0,d-1))
        env._scatter(env.alive)
        self.assertTrue(np.all((env.fx>=0)&(env.fx<5)&(env.fy>=0)&(env.fy<5)))
        np.testing.assert_array_equal(abs(env.x-env.fx)+abs(env.y-env.fy), np.ones(625))

    def test_unassisted_and_reach(self):
        _, lives = run(n=64, watch=list(range(64)), reach="toward")
        events = [(prev, f) for life in lives.values() for prev,f in zip(life, life[1:]) if "reaching" in f]
        self.assertTrue(events)
        for prev, f in events:
            def d(frame):
                return abs(frame["x"]-frame["foodX"])+abs(frame["y"]-frame["foodY"])
            self.assertEqual(d(prev)-d(f), 1)
            self.assertEqual(f["hand"], -1)
            self.assertFalse(f["picked"] or f["swallow"])

    def test_probe_does_not_change_policy(self):
        a = make("both", 10, np.random.default_rng(1))
        env = World(np.zeros(10), 1)
        p = a.probs(env.obs())
        mapping = a.mapping.copy()
        bearing_test(a, 10)
        np.testing.assert_array_equal(a.mapping, mapping)
        np.testing.assert_array_equal(p, a.probs(env.obs()))
        self.assertFalse(p[:, :4].any())
        np.testing.assert_allclose(p.sum(1),1)

    def test_food_reversal_has_no_early_effect(self):
        d1, f1 = run(n=32, watch=[1,3,8])
        d2, f2 = run(n=32, watch=[1,3,8], reverse_at=30)
        for k in f1:
            self.assertEqual(f1[k][:31], f2[k][:31])
        np.testing.assert_array_equal(d1["food"], d2["food"])


if __name__ == "__main__":
    unittest.main()
