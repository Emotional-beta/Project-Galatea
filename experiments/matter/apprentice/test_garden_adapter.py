import unittest
from io import BytesIO

from garden_adapter import DAY, PEOPLE, ChainGrove, load_person, restore_person
from continue_chain import compare
import numpy as np


class GardenAdapterTest(unittest.TestCase):
    def test_original_life(self):
        self.assertEqual(len(PEOPLE), 8)
        for path in PEOPLE:
            self.assertTrue(path.is_absolute() and path.is_file())
        original = ChainGrove.load(PEOPLE[6])
        plain = load_person(PEOPLE[6])
        self.assertEqual(plain.tick, 226 * DAY)
        compare(original, plain)
        np.testing.assert_array_equal(original.run(DAY), plain.run(DAY))
        compare(original, plain)

    def test_workshop(self):
        # This resident releases seeds on kind 3 and visits early in day 227.
        path = PEOPLE[6]
        calls = []

        def visit(tick, site):
            calls.append((tick, site))
            return len(calls) % 2 == 0

        p = load_person(path, visit)
        baseline = ChainGrove.load(path)
        baseline.finger[:, :, 3] = 0
        compare(baseline, p)
        self.assertEqual(p.release[0], 3)
        start = p.tick
        while p.tick < start + DAY:
            tick = p.tick
            before = len(calls)
            p.step()
            site, _, _, kind, effect = p.latest[0]
            if kind != 3:
                self.assertEqual(len(calls), before)
                continue
            self.assertEqual(calls[before:], [(tick, site)])
            self.assertEqual(effect, before % 2)
            self.assertEqual(p.finger[0, site, 3, -1], 2 * effect - 1)
            self.assertEqual(p.shaken[0, site], 1)
            if before == 0:
                saved = BytesIO()
                p.save(saved)
                saved.seek(0)
                restored = restore_person(saved, visit)
                compare(p, restored)
                saved_count = len(calls)
        self.assertGreaterEqual(len(calls), 2)
        np.testing.assert_array_equal(p.estate[:, :, 3], baseline.estate[:, :, 3])
        p.run(6)  # Eden's run also checks cumulative energy and elapsed seconds.
        expected = calls.copy()
        del calls[saved_count:]
        restored.run(p.tick - restored.tick)
        self.assertEqual(calls, expected)
        compare(p, restored)


if __name__ == "__main__":
    unittest.main()
