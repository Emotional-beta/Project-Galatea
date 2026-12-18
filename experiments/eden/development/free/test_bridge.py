import unittest
import numpy as np
from bridge import ARMS, HERE, SEEDS, Reader, stream, query


class BridgeTests(unittest.TestCase):
    def test_readout_matches_sequential_observer(self):
        # Keep all 1024 rows, and explicitly update a single person at a time.
        with np.load(HERE / "bridge.npz") as d:
            seed = SEEDS[0]
            selected = np.flatnonzero(d["seed"] == seed)[0]
            island = d["island"][selected]
            person = np.arange(1024) == island
            f = stream(seed,40).integers(2,size=1024)
            with np.load(HERE / f"observed-{seed}.npz") as events:
                for arm in ARMS:
                    z = Reader(seed)
                    for code in events[arm][island]:
                        if code:
                            item, outcome = divmod(int(code)-1, 2)
                            z.see(np.full(1024,item), np.full(1024,outcome),person)
                    result = query(z,f)
                    for i,k in enumerate(("normal","loss")):
                        self.assertAlmostEqual(result[i,island],d[f"all_{arm}_{k}"][selected])

    def test_delays_and_counts(self):
        for seed in SEEDS:
            with np.load(HERE / f"observed-{seed}.npz") as events, np.load(HERE / f"free-{seed}.npz") as d:
                for arm in ARMS:
                    row = events[arm]
                    self.assertFalse(row[:,:3].any())
                    active = d[arm+"_adult"]
                    swallowed = np.count_nonzero(row[:,:243], axis=1)
                    expected = d[arm+"_opportunities"] + d[arm+"_growth_alt"]
                    np.testing.assert_array_equal(swallowed[active], expected[active])


if __name__ == "__main__":
    unittest.main()
