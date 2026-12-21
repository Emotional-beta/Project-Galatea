import unittest

from glimpse_window import DAY, XY, extract, np, summarize, summarize_job


class SixthTick(unittest.TestCase):
    def test_day_side_missing_and_projection(self):
        actor = np.full((5, DAY * 2), -1)
        actor[:4, :6] = [[1, 1, 1, 5, 5, 19], [5, 1, 1, 1, 5, -1],
                         [1, 1, 5, 5, 5, 5], [1, 1, 1, 5, 5, 5]]
        actor[4, DAY-5:DAY+1] = [1, 1, 1, 5, 5, 5]
        pred = np.zeros((*actor.shape, 2))
        pred[0, 5] = XY[5]
        pred[2, 5] = XY[5] * .5
        w = extract(actor, np.zeros_like(actor), pred, np.array([1, 1, 1, 0, 1], bool), 0)
        np.testing.assert_array_equal(w["id"], [0, 1, 2])
        np.testing.assert_allclose(w["actual"], [-1, np.nan, 1])
        np.testing.assert_allclose(w["estimate"], [1, np.nan, .5])
        np.testing.assert_allclose(w["mse"], [2.5, np.nan, .15625])
        np.testing.assert_allclose(w["still"], [0, np.nan, 1])

    def test_equal_weight_and_distinct_denominators(self):
        # Person 0 has two paired cells but only the first has both sides visible.
        # Person 1 has one paired cell. Last row cannot pair across frequencies.
        w = dict(id=np.array([0,0,0,0,0,1,1,1]), peer=np.array([1,1,1,2,2,3,3,3]),
                 site=np.full(8, 5), count=np.array([2,2,2,2,2,2,2,3]), block=np.zeros(8),
                 returned=np.array([0,0,1,0,1,0,1,0], bool),
                 visible=np.array([1,1,1,1,0,1,1,1], bool))
        for k in ("still", "actual", "estimate", "mse"):
            w[k] = np.array([1,0,0,1,np.nan,0,1,1])
        records = {i: dict(id=i, seed=1, arm="stable", group="initial", cluster="a") for i in range(2)}
        raw, paired = summarize([summarize_job(w, records)])
        rows = {r["metric"]: r for r in paired if r["group"] == "pooled"
                and r["stage"] == "all" and r["count"] == "all"}
        self.assertEqual(rows["visible"]["cells"], 3)
        self.assertEqual(rows["visible"]["diff"], .25)
        self.assertEqual(rows["still"]["cells"], 2)
        self.assertEqual(rows["still"]["stay_n"], 3)
        self.assertEqual(rows["still"]["diff"], -.25)
        self.assertEqual(rows["still"]["lo"], -.25)
        self.assertEqual(raw[-1]["visible_rate"], 2/3)
        self.assertEqual(raw[-1]["still_rate"], .5)


if __name__ == "__main__":
    unittest.main()
