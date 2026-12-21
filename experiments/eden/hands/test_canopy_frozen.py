"""Synthetic recordings only. No choices or body transitions are run."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
import canopy_frozen as f
from canopy_base import np, eq
from canopy_sense import Senses


class Frozen(unittest.TestCase):
    def test_replay_against_original_senses(self):
        ids = np.array([0, 2])
        p = SimpleNamespace(seed=31, ids=np.arange(4), tick=142, asleep=np.zeros(4, bool),
                            s=np.array([.123456789, .4, .55, .68]), sleep_tau=4.2,
                            stock=np.full((4, 2), 3), provision=lambda: False,
                            tree=np.zeros((4, 2), int),
                            y=SimpleNamespace(r=np.arange(4), pos=np.arange(9, 13),
                                              energy=np.arange(76., 80.), obj=np.zeros((4, 2))))
        meta = dict(dark=np.array([True, False, True, False]), marks=np.arange(4),
                    alloc=np.array([[0], [1], [1], [0]]), partner=np.array([[1], [0], [3], [2]]))
        day = SimpleNamespace(kind=np.zeros(4, int), loaded=np.zeros(4, int))
        live, fixed = (f.net.empty(p.seed, ids) for _ in range(2))
        initial = fixed["w"].copy()
        original = original_rank = live_rank = fixed_rank = None
        for block in range(4):
            start = deepcopy(p)
            senses = Senses(p, "linked", 0, "", meta)
            if original is not None:
                senses.state, senses.rank = original, original_rank
            pos = np.zeros((4, 24), int)
            trace = np.zeros((4, 24, 16), "f4")
            for j in range(24):
                pos[:, j] = p.y.pos
                senses.sense(p, j, day)
                p.asleep = (j+p.ids) % 7 == 0
                p.y.pos = 6+(p.ids+j*3) % 13
                p.y.obj[:, 0] = (j+p.ids) % 3-1
                p.y.energy = 60.+(j+p.ids)*.5
                p.s = np.where(p.asleep, p.s*np.exp(-1/(6*p.sleep_tau)),
                               1-(1-p.s)*np.exp(-1/(6*16)))
                trace[:, j, 0] = p.y.pos
                trace[:, j, 1:3] = p.y.obj
                trace[:, j, 5] = 13*p.asleep
                trace[:, j, 6] = p.y.energy
                trace[:, j, 7] = p.s*100
                p.tick += 1
            original = senses.state
            chosen = (np.argsort(-senses.penalty, axis=2, kind="stable")[:, :, :4]
                      if block < 2 else original_rank)
            saved = dict(original, rank=chosen, nobs=senses.nobs, loss=senses.loss,
                         penalty=senses.penalty, lesion=senses.lesion)
            light = {k: getattr(senses, k)[ids, :24] for k in ("actor", "mark", "awake", "dim", "truth")}
            for i, key in enumerate(("prob", "blind", "now")):
                light[key] = senses.output[ids, :24, i]

            def stream():
                return f.observations(start, ids, pos[ids], trace[ids], light)

            a = f.replay(live, stream(), live_rank)
            b = f.replay(fixed, stream(), fixed_rank, initial)
            f.check_live("sample", block, live, a, saved, light, ids)
            eq(fixed["w"], initial)
            eq(fixed["trace"], live["trace"])
            eq(fixed["count"], live["count"])
            self.assertTrue(np.any(fixed["v"] != 0))
            self.assertTrue(np.any(live["w"] != initial))
            self.assertTrue(np.any(a["prob"] != b["prob"]))
            if block == 1:
                original_rank, live_rank, fixed_rank = chosen, a["rank"], b["rank"]
            if block >= 2:
                eq(b["rank"], fixed_rank)
                self.assertTrue(b["lesion"].any())
        light["prob"][0, 0] += .001
        with self.assertRaisesRegex(AssertionError, "sample period 4 prob"):
            f.check_live("sample", 3, live, a, saved, light, ids)

    def test_held_out_pooling(self):
        result = dict(prob=np.array([[.25, .8, .2]]), loss=np.ones((1, 7)),
                      lesion=np.zeros((1, 7, 7)), nobs=np.ones((1, 7), int))
        result["lesion"][0, 0, [0, 4]] = [7., 3.]
        result["lesion"][0, 4, [0, 4]] = [5., 2.]
        light = dict(first=np.array([[True, True, False]]), awake=np.array([[True, False, True]]),
                     truth=np.array([[1, 0, 1]]), dim=np.ones((1, 3), bool))
        early = f.held(result, light)
        result["nobs"] = 3*result["nobs"]
        light["awake"][:] = True
        late = f.held(result, light)
        scores = f.metrics([early, late])
        eq(scores["place_gap"], 2.)
        eq(scores["neighbor_gap"], -1.5)
        eq(scores["place_loss"], .5)
        eq(scores["opportunities"], 3)
        np.testing.assert_allclose(scores["fruit_brier"], (2*.75**2+.8**2)/3)
        light["first"][:] = False
        none = f.metrics([f.held(result,light)])
        eq(none["opportunities"],0)
        eq(none["fruit_brier"],0.)

    def test_paired_interval(self):
        rows = []
        for i in range(8):
            row = dict(group="initial" if i < 4 else "replication", id=i, seed=7, cluster=i//2)
            for k in f.METRICS:
                row["live_"+k], row["fixed_"+k] = i+2, i
            rows.append(row)
        summary = f.summarize(rows)
        self.assertEqual(len(summary), 45)
        for r in summary:
            if r["model"] == "live-fixed":
                self.assertEqual((r["mean"], r["lo"], r["hi"]), (2., 2., 2.))
            if r["group"] == "pooled":
                self.assertEqual((r["n"], r["clusters"]), (8, 4))


if __name__ == "__main__":
    unittest.main()
