import unittest
import numpy as np

from retention import Head, MODES, challenge, intervene, schedule


class CountHead(Head):
    updates = 0

    def learn(self, rec):
        self.updates += 1
        return super().learn(rec)


class Tests(unittest.TestCase):
    def setUp(self):
        tables = [schedule(i) for i in range(10)]
        self.s = {k: np.stack([d[k] for d in tables], 1) for k in tables[0]}
        rng = np.random.default_rng(81)
        self.model = CountHead(rng.normal(size=(10,5,8)), rng.normal(size=(10,9)))

    def test_no_preview(self):
        for i in range(10):
            table = schedule(i)
            old = {tuple(x[:4]): x[4] for x in table["old"]}
            seen = set()
            for key in ("initial", "during", "later"):
                seen.update(tuple(x[:4]) for x in table[key])
            for x in table["novel"]:
                self.assertNotIn(tuple(x[:4]), seen)
            for x in table["reverse"]:
                self.assertEqual(1-old[tuple(x[:4])], x[4])
            np.testing.assert_array_equal(table["shuffle"][:, :4], table["bank"][:, :4])
            np.testing.assert_array_equal(np.sort(table["shuffle"][:, 4]), np.sort(table["bank"][:, 4]))

    def test_budget(self):
        results = {m: intervene(self.model, self.s, m) for m in MODES}
        for name, head in results.items():
            self.assertEqual(head.updates, 32 if name in ("rest", "shrink") else 64)
        for attr in ("m", "u"):
            np.testing.assert_array_equal(getattr(results["awake"], attr), getattr(results["replay"], attr))
        np.testing.assert_array_equal(results["rest"].u*.5, results["shrink"].u)
        self.assertEqual(self.model.updates, 0)

    def test_challenge_isolation(self):
        before = self.model.u.copy()
        score, cost, reached = challenge(self.model, self.s["novel"])
        np.testing.assert_array_equal(self.model.u, before)
        self.assertEqual(self.model.updates, 0)
        self.assertTrue((cost[reached == 0] == 32).all())
        self.assertTrue(((cost>=8)&(cost<=32)).all())
        self.assertTrue(((score>=0)&(score<=1)).all())

    def test_single(self):
        i = 4
        single = CountHead(self.model.m[[i]], self.model.u[[i]])
        for x in self.s["initial"]:
            self.model.learn(x)
            single.learn(x[[i]])
        np.testing.assert_array_equal(single.u, self.model.u[[i]])
        np.testing.assert_array_equal(single.m, self.model.m[[i]])


if __name__ == "__main__":
    unittest.main()
