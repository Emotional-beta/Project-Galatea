"""Synthetic standardized clips only."""
import unittest
from glimpse_layers import decompose, person, net, np, eq, TERMS, separate
from glimpse_panel import replay


class Layers(unittest.TestCase):
    def test_paired_effects(self):
        def row(c,b,flip,value):
            return dict(seed=1,arm="a",id=flip,condition=c,block=b,clips=1,flip=flip,
                        **{"gap_"+k:value for k in TERMS})
        rows = [r for f in (0,1) for r in (row("start",-1,f,.02),row("linked",0,f,.06),
                                            row("reverse",0,f,-.04))]
        for r in separate(rows):
            base = r["block"]<0
            self.assertAlmostEqual(r["fixed_total"],.02 if base else .01)
            self.assertAlmostEqual(r["reversal_total"],0 if base else .05*(1-2*r["flip"]))
            self.assertAlmostEqual(r["drift_total"],0. if base else -.01)

    def setUp(self):
        self.rng = np.random.default_rng(24)
        self.state = net.empty(1, [0, 1])
        self.clips = dict(id=np.array([1, 0, 1]), x=self.rng.uniform(-1, 1, (3, 10, 7, 2)),
                          seen=np.ones((3, 10, 7), bool), awake=np.ones((3, 10), bool),
                          trace=self.rng.uniform(-1, 1, (3, 14)))
        self.clips["x"][:, :, 6] = 0.
        self.clips["seen"][:, :, 6] = False

    def terms(self):
        for array in (*self.clips.values(), *self.state.values()):
            array.flags.writeable = False
        prob = replay(self.state, self.clips)
        frozen = replay(self.state, self.clips, frozen=True)
        result = decompose(self.state, self.clips, frozen, prob)
        eq(result[..., 0], frozen)
        eq(result[..., -1], prob)
        np.testing.assert_allclose(result[..., :-1].sum(-1), prob, atol=1e-15, rtol=0)
        return result

    def test_bias_only(self):
        self.state["w"][:] = 0
        values = self.terms()
        eq(values[..., 1], 0.)
        bias = 0.
        for j in range(4):
            change = .007/(1+.0008*j)**.6*(1.-bias)
            expected = np.tile(.5*change*np.array([-1., 1., -1., 1.]), (3, 1))
            np.testing.assert_allclose(values[..., 2+j], expected, atol=1e-15, rtol=0.)
            bias += change

    def test_panel_and_direction(self):
        self.state["v"][:] = self.rng.normal(0, .04, self.state["v"].shape)
        self.state["v"][0, 12, -1] = 2.
        self.state["count"][:] = 12345
        values = self.terms()
        eq(values[1, :, -1], 1.)
        assert np.any(values[:, :, 1] != 0.)
        base = person(values, 0, "start")
        flipped = person(values, 1, "mixed")
        reverse = person(values, 1, "reverse")
        self.assertNotEqual(base["gap_total"], 0.)
        for k in TERMS:
            self.assertEqual(base["gap_"+k], base["b_"+k]-base["a_"+k])
            self.assertEqual(base["gap_"+k], -flipped["direction_"+k])
            self.assertEqual(base["gap_"+k], reverse["direction_"+k])
        empty = person(values[:0], 0, "linked")
        for k in empty:
            expected = .5 if k in ("a_frozen", "b_frozen", "a_total", "b_total") else 0.
            self.assertEqual(empty[k], expected)


if __name__ == "__main__":
    unittest.main()
