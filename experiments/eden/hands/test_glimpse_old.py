import unittest

from glimpse_old import G, HISTORY, fruit, matches, np, windows


class PriorCounts(unittest.TestCase):
    def test_previous_cycles_only(self):
        history = np.full((3, HISTORY + 24), -1)
        history[0, [0, 23, 48]] = 0
        history[1, [0, 24]] = [0, 1]
        history[:, HISTORY:] = 1
        f = fruit(history, np.arange(3), np.full(3, 4), 100)
        G.eq(f["same"], [True, False, False])
        G.eq(f["count"], [3, 2, 0])
        G.eq(f["rounds"], [2, 2, 0])
        G.eq(f["cycle_lag"], [24, 48, -1])
        G.eq(f["decision_lag"], [28, 52, -1])

    def test_no_reuse_or_cross_person_pairing(self):
        f = dict.fromkeys(("seed", "arm", "layout", "count", "lag"), np.ones(6, int))
        f.update(id=np.array([1, 1, 1, 2, 2, 2]), rounds=np.array([1, 1, 2, 2, 2, 3]),
                 same=np.ones(6, bool))
        self.assertEqual(matches(f, f["same"], "lag"), [1, 0, 1])

    def test_visibility_partner_day_and_gaps(self):
        actor = np.full((6, G.DAY + 1), -1)
        actor[:5, :5] = [[1, 1, 1, 5, 5], [19, 1, 1, 19, 19], [1, 1, 5, 5, 5],
                         [-1, 1, 1, 5, 5], [5, 1, 1, 1, 5]]
        actor[5, -5:] = [1, 1, 1, 5, 5]
        partner = np.zeros_like(actor)
        partner[4, 2] = 1
        w = windows(actor, partner, 0)
        G.eq(w["id"], [0, 1, 2])
        G.eq(w["returned"], [False, True, False])
        G.eq(w["count"], [2, 3, 3])


if __name__ == "__main__":
    unittest.main()
