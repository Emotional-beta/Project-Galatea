import unittest

from canopy_base import eq, np
from canopy_witness import first_answer, measures, predictions, relation, summarize


class WitnessTests(unittest.TestCase):
    def test_first_clear_awake_tick_and_same_partner_on_return(self):
        shape = (4, 48)
        light = dict(awake=np.ones(shape, bool), dim=np.ones(shape, bool),
                     truth=np.zeros(shape, int), actor=np.full(shape, -1),
                     partner=np.full(shape, 8))
        light["dim"][:, [2, 4, 6, 7, 24]] = False
        light["awake"][:, 4] = False
        light["truth"][:, 6] = 1
        light["actor"][0, [2, 6]] = 5
        light["actor"][1, 6] = 5
        light["partner"][1, 6] = 7
        # The last decision has a clear answer only in the next cycle.
        answer, delay, together = first_answer(light, np.arange(4), np.array([2, 2, 2, 8]),
                                               np.array([5, 5, -1, 19]), np.full(4, 8))
        eq(answer, [1, 1, 1, -1])
        eq(delay, [4, 4, 4, -1])
        eq(together, [True, False, False, False])

    def test_all_decisions_scored_and_early_answers_masked(self):
        d = dict(block=np.array([0, 0, 1, 1, 2, 2, 3, 3]), id=np.full(8, 4),
                 truth=np.array([1, 0, 0, 1, 1, 0, 1, 1]),
                 landing=np.array([5, 5, 5, -1, 5, 5, -1, 19]),
                 texture=np.array([1, 1, 2, -1, 1, 2, -1, 1]),
                 tick=np.arange(8)*24+5, landed_at=np.arange(8)*24+3,
                 probe=np.array([np.nan]*4+[.5, 4/9, .5, .5]))
        answer = np.array([1, -1, 0, 1])
        p = predictions(d, answer)
        eq(p["witness"], [5/9, 4/9, .5, .5])
        eq(p["witness_merged"], [.5]*4)
        eq(p["probe_merged"], [5/11, 5/11, .5, .5])
        a, gaps = measures(d, np.array([4, 7]), answer, np.array([3, -1, 1, 2]),
                           np.array([True, False, False, False]))
        eq(gaps["landing"], [5, -1, 3, -1])
        eq(gaps["paired_decision"], [3, -1, 1, -1])
        for k, n in dict(early=4, answered=3, landings=3, training=2, together=1,
                         decision_ticks=6, landing_ticks=8, late=4, late_landings=3).items():
            eq(a[k], [n, 0])
        eq(a["chance"], [.25, 0])
        np.testing.assert_allclose(a["witness"], [((4/9)**2+.25)/2, 0])
        d["probe"][-1] = .51
        with self.assertRaises(AssertionError):
            predictions(d, answer)

    def test_both_neighbors_determine_relation(self):
        row = dict(id=2, peer0=1, peer1=0, mirror=1)
        self.assertEqual(relation(row, np.array([1, 1, 0])), "same")
        self.assertEqual(relation(row, np.array([1, 0, 0])), "mixed")
        self.assertEqual(relation(row, np.array([1, 1, 1])), "opposite")

    def test_branch_pairing_with_zero_opportunities(self):
        rows = []
        for j in range(2):
            row = dict(group="initial", cluster="a", relation="mixed", seed=1, id=j)
            for c, risk in (("linked", .15), ("separate", .25)):
                vals = dict(early=1, answered=1, landings=1, training=1, together=1,
                            late=j, late_landings=j, decision_ticks=1, paired_decision_ticks=1,
                            landing_ticks=2, chance=.25*j, probe=.1*j, probe_merged=.2*j,
                            witness=risk*j, witness_merged=.25*j)
                row.update({c+"_"+k: v for k, v in vals.items()})
            rows.append(row)
        effects, totals = summarize(rows)
        paired, = [r for r in effects if r["group"] == "initial" and r["relation"] == "mixed"
                   and r["metric"] == "witness" and r["branch"] != r["control_branch"]]
        self.assertEqual((paired["n"], paired["clusters"]), (2, 1))
        np.testing.assert_allclose([paired[k] for k in ("diff", "lo", "hi")], .05)
        self.assertEqual(totals[0]["late"], 1)


if __name__ == "__main__":
    unittest.main()
