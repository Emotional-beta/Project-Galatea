import unittest

import numpy as np

if __package__:
    from .elastic import shear
else:
    from elastic import shear


def checker(h, w):
    return (-1) ** np.indices((h, w)).sum(axis=0)


def dense_reference(q, locks):
    """Enumerate neighbors at each hinge, then project by dense SVD."""
    h, w = q.shape
    rows = []

    def add(a, b):
        d = np.subtract(b, a)[::-1]
        row = np.zeros((h, w, 2))
        row[a] = d / np.linalg.norm(d)
        row[b] = -row[a]
        rows.append(row.ravel())

    for y, x in np.ndindex(q.shape):
        if not q[y, x]:
            continue
        neighbors = []
        for i, j in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= i < h and 0 <= j < w and q[i, j] == -q[y, x]:
                if (i, j) > (y, x):
                    add((y, x), (i, j))
                if locks[y, x]:
                    for a, b in neighbors:
                        if i != a and j != b:
                            add((a, b), (i, j))
                neighbors.append((i, j))
    if not rows:
        return 0.0
    A = np.stack(rows)
    b = A[:, :2*w:2].sum(axis=1)
    free = A[:, 2*w:-2*w]
    u = np.linalg.lstsq(free, -b, rcond=1e-12)[0]
    return np.linalg.norm(free @ u + b) ** 2


class ShearTests(unittest.TestCase):
    def test_two_rows(self):
        q = checker(2, 5)
        self.assertAlmostEqual(shear(q, q != 0), 8.0)
        # Two opposite hinges contribute twice to a single diagonal.
        self.assertAlmostEqual(shear(q[:, :2], np.eye(2)), 1.0)
        self.assertAlmostEqual(shear([[1, -1], [-1, 0]], np.ones((2, 2))), 0.5)

    def test_three_rows(self):
        # Middle row translates by 1/2. Each outer node minimizes
        # 2*v**2 + 2*(1/2-v)**2 at |v|=1/4, saving 1/4 from K=3.
        q = checker(3, 4)
        self.assertAlmostEqual(shear(q, q != 0), 2.5)

    def test_free_modes(self):
        q = checker(16, 16)
        self.assertEqual(shear(q, np.zeros_like(q)), 0.0)
        q[-2] = 0
        self.assertLess(shear(q, np.ones_like(q)), 1e-10)
        self.assertEqual(shear(np.zeros_like(q), np.ones_like(q)), 0.0)

    def test_dense_reference_symmetry_and_monotonicity(self):
        rng = np.random.default_rng(423)
        for _ in range(40):
            q = checker(5, 6) * rng.choice([0, 1, -1], (5, 6), p=[.08, .87, .05])
            sample = rng.random(q.shape)
            locks = sample < .6
            k = shear(q, locks)
            self.assertAlmostEqual(k, dense_reference(q, locks), delta=1e-10)
            self.assertAlmostEqual(k, shear(-q, locks), delta=1e-10)
            for axis in (0, 1):
                reflected = shear(np.flip(q, axis), np.flip(locks, axis))
                self.assertAlmostEqual(k, reflected, delta=1e-10)
            self.assertLessEqual(k, shear(q, sample < .9) + 1e-10)
