"""004-G. Small in-memory checks of paired completion and learning."""
from copy import deepcopy
import unittest

import numpy as np
from numpy.testing import assert_array_equal as eq, assert_allclose as close

from canopy_net import D, G, H, empty, step


class Check(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).uniform(-1, 1, (2, G, 2))
        self.seen = np.ones((2, G), bool)
        self.awake = np.ones(2, bool)
        self.mask = np.arange(G) % 2 == 0
        self.rank = np.arange(2*G*4, dtype="i4").reshape(2, G, 4) % H
        self.state = empty(14, [35, 9])

    def tick(self, state):
        return step(state, self.x, self.seen, self.awake, self.mask, self.rank)

    def test_first_read_and_simultaneous_gradient(self):
        w = self.state["w"].copy()
        for a in self.tick(self.state):
            eq(a, 0.)
        eq(self.state["w"], w)
        eq(self.state["count"], 1)
        self.state["count"][0] = 100*np.arange(G)
        self.seen[0, 3] = False
        self.x[0, 3] = 0.
        before = deepcopy(self.state)
        pred, dropped, activity, lesion = self.tick(self.state)
        dw = np.zeros_like(w[0])
        for g in range(G):
            u = np.r_[self.x[0].ravel(), before["trace"][0], 1.]
            pair = slice(2*g, 2*g+2)
            u[:-1].reshape(2, G, 2)[:, g] = 0.
            v = before["v"][0, pair]
            h = np.tanh(w[0] @ u)
            close(pred[0, g], v @ np.r_[h, 1.])
            close(activity[0, g], h[:, None]*v[:, :H].T)
            for r in range(G):
                cut = h.copy()
                cut[self.rank[0, r]] = 0.
                close(lesion[0, g, r], v @ np.r_[cut, 1.])
            rate = .007/(1 + .0008*before["count"][0, g])**.6
            e = rate*(self.x[0, g] - pred[0, g])*self.seen[0, g]
            dw += np.outer((e @ v[:, :H])*(1 - h*h), u)
            close(self.state["v"][0, pair], v + np.outer(e, np.r_[h, 1.]))
            u[:-1].reshape(2, G, 2)[:, self.mask] = 0.
            close(dropped[0, g], v @ np.r_[np.tanh(w[0] @ u), 1.])
        close(self.state["w"][0] - w[0], dw, atol=1e-15)
        eq(self.state["count"], before["count"] + self.seen)
        eq(self.state["trace"], .85*before["trace"] + .15*self.x.reshape(2, D))

    def test_no_visibility_and_sleep(self):
        self.tick(self.state)
        before = deepcopy(self.state)
        self.seen[0] = False
        self.awake[1] = False
        with self.assertRaises(ValueError):
            self.tick(self.state)
        self.x.fill(0.)
        self.tick(self.state)
        for key in ("w", "v", "count"):
            eq(self.state[key], before[key])
        eq(self.state["trace"], .85*before["trace"])

    def test_holdout_and_diagnostic_isolation(self):
        self.tick(self.state)
        other = deepcopy(self.state)
        plain = deepcopy(self.state)
        read = self.tick(self.state)
        pred, dropped, activity, lesion = step(
            plain, self.x, self.seen, self.awake, np.zeros(G, bool))
        self.assertIsNone(lesion)
        eq(read[0], pred)
        eq(pred, dropped)
        eq(read[2], activity)
        for key in plain:
            eq(plain[key], self.state[key])
        self.x[:, self.mask] *= -1
        other["trace"].reshape(2, G, 2)[:, self.mask] *= -1
        eq(self.tick(other)[1], read[1])
        self.x[:, self.mask] *= -1
        replay = empty(14, [35, 9])
        self.tick(replay)
        self.x[:, 1] *= -1
        replay["trace"][:, 2:4] *= -1
        for a, b in zip(self.tick(replay), read):
            eq(a[:, 1], b[:, 1])

    def test_independent_batches_and_resume(self):
        one = empty(14, [9])
        for t in range(4):
            self.x *= -.9
            if t == 2:
                one = {key: value[1:].copy() for key, value in self.state.items()}
            batch = self.tick(self.state)
            single = step(one, self.x[1:], self.seen[1:], self.awake[1:],
                          self.mask, self.rank[1:])
            for a, b in zip(batch, single):
                eq(a[1:], b)
            for key in one:
                eq(self.state[key][1:], one[key])


if __name__ == "__main__":
    unittest.main()
