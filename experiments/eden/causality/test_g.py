"""End-to-end checks on the paired 001-G outputs and reusable memories."""
import json
import unittest

from living import Life, LENGTH, WARM
from continuation import arrays, resume
from mechanism import ROOT, OUT, KINDS, SETS, SEEDS, np, entry, generator
from questions import soft, NROUND, Personal
from g_stats import read


class Continuation(unittest.TestCase):
    def test_001g_start_and_memory(self):
        config=json.loads((ROOT/"baseline-001g-v1.json").read_text(encoding="utf8"))
        self.assertEqual(config["worlds"],list(KINDS))
        self.assertEqual(config["body"]["outings"],LENGTH)
        self.assertEqual(config["body"]["without_switch"],WARM)
        self.assertEqual(config["separate_food_tasks"]["trials"],NROUND*2)
        for name,seeds in SETS.items():
            self.assertEqual(config["cohorts"][name],list(seeds))
            count=0
            for seed in seeds:
                n=entry(seed)["alive"].shape[1]
                count+=n
                with self.subTest(seed=seed), np.load(OUT/f"free-memory-{seed}.npz") as m, np.load(OUT/f"first-{seed}.npz") as z:
                    order=generator(seed,31).permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
                    np.testing.assert_array_equal(order,m["order"])
                    np.testing.assert_array_equal(m["nf"].sum(1),2*NROUND)
                    np.testing.assert_array_equal(m["nt"].sum((1,2,3)),2*NROUND)
                    np.testing.assert_array_equal(m["ns"].sum((1,2)),m["nf"][:,1:].sum(1))
                    np.testing.assert_array_equal(m["first"].sum(1),10*m["trays"].sum((1,2,3))-m["ns"][:,:,1:].sum((1,2)))
                    p=soft((10.+m["first"])/(2.+m["nf"])-[0,1,1,1],.48)
                    np.testing.assert_allclose(p,z["use"][:,-1])
                    for regime in ("use","locked"):
                        np.testing.assert_allclose(z[regime].sum(-1),1)
                with np.load(OUT/f"seek-{seed}.npz") as z, np.load(OUT/f"seek-memory-{seed}.npz") as m:
                    np.testing.assert_array_equal(z["locked_tail"][:,0],z["bonus_tail"][:,0])
                    person=Personal(n)
                    for k in m.files:
                        setattr(person,k,m[k])
                    np.testing.assert_array_equal(person.test().astype(np.float32),z["use"][:,-1])
            self.assertEqual(count,config["paired"][name])

    def test_paired_life(self):
        seed=SEEDS[0]
        with np.load(OUT/f"life-{seed}.npz") as data:
            for w in range(3):
                life=Life(seed,1)
                track,_,elapsed=life.journey(w,"mark")
                np.testing.assert_array_equal(track,data["1_mark_track"][min(w,1)])
                np.testing.assert_array_equal(elapsed,data["1_mark_duration"][min(w,1)])
                life.at+=elapsed
                restored=dict(arrays(resume(seed,1,w)))
                for k,x in arrays(life):
                    np.testing.assert_array_equal(x,restored[k])

    def test_batch_controls(self):
        rows=read("batches")
        self.assertEqual([int(x["seed"]) for x in rows],list(SEEDS))
        for x in rows:
            self.assertGreater(float(x["visible"]),0)
            self.assertLess(float(x["crossed"]),0)


if __name__=="__main__":
    unittest.main()
