"""004-G. Controlled observations and paired scores, without advancing a life."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from canopy_score import (BEGIN, CYCLE, SPAN, STAGES, arrivals, bootstrap, decision, eq,
                          metrics, np, probe, read_block, save, summarize, utility)


class Check(unittest.TestCase):
    def test_visible_landing(self):
        actor = np.full((1, 2*CYCLE), -1)
        actor[0, :9] = [5, 5, 6, 5, -1, 19, 18, 19, 19]
        actor[0, CYCLE-1:CYCLE+1] = [6, 5]
        mark = np.where(actor >= 0, 2, -1)
        j = np.array([0, 1, 2, 3, 5, 7, 10, CYCLE, CYCLE+1])
        last, site, tag = arrivals(actor, mark, np.zeros_like(j), j)
        eq(last, [-1, -1, -1, 3, 3, 7, 7, -1, -1])
        eq(site, [-1, -1, -1, 5, 5, 19, 19, -1, -1])
        eq(tag, [-1, -1, -1, 2, 2, 2, 2, -1, -1])

    def test_personal_frozen_probe(self):
        data = dict(id=[0, 0, 1, 0, 0, 0, 0, 1, 0], block=[0, 1, 1, 2, 2, 2, 2, 2, 3],
                    landing=[5, 5, 5, 5, 19, -1, 5, 5, 5], texture=[2, 2, 2, 2, 2, -1, 1, 2, 2],
                    truth=[1, 1, 0, 0, 0, 1, 0, 1, 1])
        out = probe({k: np.array(v) for k, v in data.items()})
        self.assertTrue(np.isnan(out[:3]).all())
        eq(out[3:], [.6, .5, .5, .5, 4/9, .6])

    def test_action_values(self):
        choices = np.tile([-1, 0, 1, 2, 3], (4, 1))
        v = utility(choices, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        eq(v[:, 1], [1, -1, -1, 1])
        eq(v[:, 2], -v[:, 1])
        eq(v[:, [0, 3, 4]], 0)

    def test_files_and_empty_person(self):
        ids = np.array([0, 2])
        meta = dict(ids=np.arange(3), begin=BEGIN+2*SPAN)
        z = np.zeros((3, SPAN), "i1")
        first, awake = z.astype(bool), z.astype(bool)
        first[0, [4, 24, 48]] = True
        awake[0, [4, 24]] = True
        first[1, 4] = awake[1, 4] = True
        actor = z-1
        actor[0, 2:4] = [6, 5]
        opts = np.full((*z.shape, 6), -2, "i1")
        opts[0, 4] = [0, 1, 0, 3, 0, 1]
        opts[0, 24] = [1, 3, 3, 1, 1, 0]
        trace = np.zeros((*z.shape, 16), int)
        trace[:, :, 6] = 40
        trace[0, :2, 5] = [11, 12]
        trace[0, [4, 24], 0] = [5, 19]
        trace[2, 1, 6] = 25
        eat = z.astype(bool)
        eat[0, 0] = True
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "pair.npz"
            save(root/"light"/name, **meta, dark=np.array([True, False, True]),
                 first=first, awake=awake, actor=actor, mark=np.where(actor >= 0, 7, -1),
                 partner=z+1, prob=z+.25, blind=z+.5, now=z+.75, opts=opts, truth=z,
                 fertile=np.array([0, 1, 0]), mirror=np.array([True, True, True]))
            save(root/"raw"/name, **meta, trace=trace, eat=eat, op=z-1, phase=z-1, drop=z)
            data, body = read_block(root, name, ids, 2)
        eq(data["tick"], meta["begin"]+np.array([4, 24]))
        eq(data["opposite"], False)
        eq(data["landing"], [5, -1])
        eq(body["meals"], [2, 0])
        eq(body["low"], [0, 10])
        eq(body["basket"], [1, 0])
        eq(body["rich"], [1, 0])
        data["probe"] = probe(data)
        counts, means = metrics(data, ids, STAGES["late"])
        eq(counts["cycles"], 2*SPAN//CYCLE)
        eq(counts["arrived_rich"], [1, 0])
        eq(counts["arrived_poor"], [1, 0])
        eq(counts["opportunities"], [2, 0])
        eq(counts["visible"], 0)
        eq(counts["landings"], [1, 0])
        eq(counts["blind_changed"], [2, 0])
        eq(counts["blind_reversed"], [1, 0])
        eq(counts["same_blind_win"], [1, 0])
        eq(counts["same_blind_loss"], [1, 0])
        eq(means["chance"], [.25, 0])
        eq(means["network"], [.0625, 0])
        eq(means["action"], [0, 0])
        eq(means["blind_action"], [-.5, 0])
        eq(means["landing_action"], [1, 0])
        eq(means["opposite_action"], 0)
        empty, avg = metrics(data, ids, (3,))
        eq(empty.pop("cycles"), SPAN//CYCLE)
        for x in (*empty.values(), *avg.values()):
            eq(x, 0)

    def test_cluster_draws(self):
        rows = [dict(cluster=c) for c in "aabccdeffffff"]
        v = np.arange(len(rows), dtype=float)[:, None]
        who = np.array([r["cluster"] for r in rows])
        draws = np.random.default_rng(404512).choice(np.unique(who), size=(5000, 6))
        weights = (draws[:, :, None] == who).sum(1)
        reference = (weights @ v[:, 0])/weights.sum(1)
        result, = bootstrap(rows, v)
        eq(result, [v.mean(), *np.quantile(reference, [.025, .975])])

    def test_thresholds_and_replication(self):
        counts = [dict(condition="linked", metric=k, people=48, neighborhoods=12)
                  for k in ("opportunities", "landings", "blind_changed")]
        effects = [dict(metric=m, comparison=c, lo=1.) for m in ("probe", "network", "action", "cost")
                   for c in ("blind", "chance", "separate", "flat", "screen")]
        self.assertTrue(all(decision(counts, effects).values()))
        counts[1]["people"] = 47
        counts[2]["neighborhoods"] = 11
        next(r for r in effects if (r["metric"], r["comparison"]) == ("network", "blind"))["lo"] = 0.
        flags = decision(counts, effects)
        self.assertTrue(flags["body"] and flags["opportunity"])
        self.assertFalse(flags["probe"] or flags["network"] or flags["action"])
        rows = [dict(group=g, stage=s, cluster=g, seed=0, id=0)
                for g in ("initial", "replication") for s in STAGES]
        with patch("canopy_score.paired", return_value=()), patch("canopy_score.decision",
                   side_effect=[dict(action=True), dict(action=False), dict(action=True)]):
            _, _, gates = summarize(rows, ())
        eq([r["action"] for r in gates], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
