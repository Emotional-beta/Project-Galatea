"""Run from window/ with python -B -m unittest test_flowers."""
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import flowers as f
from travel import body_bytes
from learner import K


class FlowersTest(unittest.TestCase):
    def check_segment(self, body, minds, people, steps):
        tape = f.Tape(body, steps).capture(body)
        updated, log = f.advance(body, minds, tape)
        np.testing.assert_array_equal(log['ids'], body.ids)
        for r, person in enumerate(people):
            before = person.nights
            expected = person.run(steps)
            start, stop = log['offsets'][r:r+2]
            np.testing.assert_array_equal(log['pred'][start:stop], expected)
            self.assertEqual(log['learned'][r], len(expected))
            if len(expected):
                np.testing.assert_array_equal(log['new'][start:stop], person.memo['new'][-len(expected):])
            self.assertEqual(log['sleeps'][r], person.nights - before)
            self.assertEqual(log['replays'][r], K * (person.nights - before))
            self.assertEqual(body_bytes(body.select([r])), body_bytes(person.body))
            for name in ('weights', 'eyes', 'memo', 'latest', 'nights'):
                np.testing.assert_array_equal(updated[name][r], getattr(person, name))
        return updated

    def test_resume_asleep(self):
        body, minds = f.load(12301, 'stable')
        self.assertEqual(body.ids.tolist(), [609])
        person = f.choose(body, minds, 0)
        probe = body.select([0])
        sleeping = f.Tape(probe, f.DAY).capture(probe).trace[0,:,5] == 13
        stop = int(np.flatnonzero(sleeping & ~np.r_[body.asleep, sleeping[:-1]])[0]) + 1
        minds = self.check_segment(body, minds, [person], stop)
        self.assertTrue(body.asleep[0])
        with TemporaryDirectory() as folder:
            f.save(body, minds, folder, 'sleep.npz')
            body, minds = f.restore(folder, 'sleep.npz')
            self.check_segment(body, minds, [person], 2*f.DAY - stop)

    def test_reordered_pair(self):
        body, minds = f.load(27019, 'stable')
        rows = [1, 0]
        pair = body.select(rows)
        selected = {k: a[rows] for k, a in minds.items() if k != 'body_sha256'}
        self.check_segment(pair, selected, [f.choose(body, minds, r) for r in rows], f.DAY)


if __name__ == '__main__':
    unittest.main()
