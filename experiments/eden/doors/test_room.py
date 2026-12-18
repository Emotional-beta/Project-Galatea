import unittest

import numpy as np

from room import Room


class RoomTest(unittest.TestCase):
    def test_practice_and_transfer(self):
        initial = np.full(1024, 16)
        room = Room(31, initial)
        np.testing.assert_array_equal(room.energy, initial)
        np.testing.assert_array_equal(np.unique(room.side), [0, 1])
        np.testing.assert_array_equal(np.unique(room.trials), [1, 2, 3, 4])
        self.assertTrue(.20 < room.practice_first.mean() < .30)
        self.assertTrue(room.practice_last.all())
        np.testing.assert_array_equal(room.practice, room.trials[:, None] <= np.arange(1, 7))

        a = np.zeros(len(initial), bool)
        for _ in range(6):
            self.assertTrue(room.step(a, ~a).all())
        self.assertFalse(room.step(a, a).any())
        self.assertTrue(room.alive.all())
        self.assertTrue(room.step(~a, ~a).all())
        np.testing.assert_array_equal(room.energy, 22)
        np.testing.assert_array_equal(initial, 16)

    def test_opening_precedes_delayed_nutrition(self):
        room = Room(19, [16, 17, 18, 23, 24, 160])
        a = np.zeros(6, bool)
        for _ in range(2):
            room.step(a, np.array([False] * 5 + [True]))
        np.testing.assert_array_equal(room.energy, [0, 1, 2, 7, 8, 160])
        np.testing.assert_array_equal(room.step(a, ~a), [False, False, True, True, True, True])
        np.testing.assert_array_equal(room.energy, [0, 0, 0, 0, 10, 160])
        np.testing.assert_array_equal(room.alive, [False] * 4 + [True, True])
