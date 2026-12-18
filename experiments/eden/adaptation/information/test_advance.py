import unittest
from unittest.mock import patch

import numpy as np

import advance
import scent


class AdvanceTests(unittest.TestCase):
    def test_labels_cannot_change_side_or_survival(self):
        d = advance.simulate(scent.DEV, 128)
        for a, b in (("equal", "swap"), ("pay_signal", "pay_noise")):
            for k in ("right", "views", "paid", "p_right", "death", "energy"):
                np.testing.assert_array_equal(d[a + "_" + k], d[b + "_" + k])
            begin = 2 if a == "equal" else 0
            total = d[a + "_signal"] + d[b + "_signal"]
            np.testing.assert_array_equal(total[:, begin:], d[a + "_views"][:, begin:])
            self.assertTrue(total[:, begin:].sum() > 0)

    def test_wait_until_food_returns_and_charge_same_step(self):
        env = scent.World([0, 0], 7)
        env.t = scent.START
        env.x[:] = env.fx
        env.y[:] = env.fy
        env.energy[:] = 65
        net = scent.EventNet("both", 2, np.random.default_rng(8), rule="history")
        draws = scent.Draws(np.random.SeedSequence(9), 2)
        draws.key[:] = [1, 0]
        draws.pick[0] = 0.99
        draws.food[0] = 0
        draws.sniff[0] = 0
        log = []
        step = scent.World.step

        def record(world, actions):
            log.append(actions.copy())
            return step(world, actions)

        with patch.object(advance, "END", 265), patch.object(scent.World, "step", record):
            d = advance.branch(env, net, np.zeros(2, int), draws, 512, 0.5)
        np.testing.assert_array_equal(np.array(log)[:, 0], [4, 4, 4, 4, 0, 2, 4, 4, 4])
        np.testing.assert_array_equal(d["energy"], [65.5, 66])
        np.testing.assert_array_equal(d["completed"], [[0, 1], [1, 0]])


if __name__ == "__main__":
    unittest.main()
