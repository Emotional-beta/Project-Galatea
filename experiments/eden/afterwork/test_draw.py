import unittest
from f_draw import intervals, np, tally


class DrawTest(unittest.TestCase):
    def test_shifting_an_unchanged_exit_interval(self):
        p = np.array([[.2,.1,.2,.3,0,.2]])
        q = np.array([[.2,.2,.2,.2,0,.2]])
        minimum, flips = intervals(p,q)
        self.assertAlmostEqual(minimum[0],0)
        self.assertAlmostEqual(flips[0],.2)
        result = tally(p,q,np.array([.35]))
        self.assertEqual(result['only_interval'],1)
        self.assertEqual(result['both'],0)

    def test_nested_exit_intervals(self):
        p = np.array([[.2,.1,.2,.3,0,.2]])
        q = np.array([[.2,.1,.3,.2,0,.2]])
        minimum, flips = intervals(p,q)
        self.assertAlmostEqual(minimum[0],.1)
        self.assertAlmostEqual(flips[0],.1)
        self.assertEqual(tally(p,q,np.array([.55]))['both'],1)
        self.assertEqual(tally(p,q,np.array([.75]))['only_probability'],1)
