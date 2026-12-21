"""Integration of workshop recall with Eden save and restore."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

# Eden's daylife imports its own top-level module named life.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.matter.apprentice.life import DAY, PEOPLE, START, Workshop, identity, run_branch, visits
from garden_adapter import load_person, restore_person
from continue_chain import compare


class LifeTest(unittest.TestCase):
    def test_segment_replay(self):
        self.assertEqual({identity(i)["key"] for i in (1, 2, 3)}, {12601609})
        branch = 6
        key = identity(branch)["key"]
        shop = Workshop(key, [])
        direct = load_person(PEOPLE[branch], shop)
        direct.run(3 * DAY)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / str(branch)
            run_branch(branch, root, days=1, segment=1)
            # Simulate a stop after writing audit and before committing the state.
            (folder / "day228.csv").write_text("unfinished")
            summary = run_branch(branch, root, days=3, segment=1, resume=True)
            self.assertEqual(summary, run_branch(branch, root, days=3, segment=1, resume=True))
            rows = [row for day in range(START + 1, START + 4)
                    for row in visits.read(folder / f"day{day}.csv")]
            replay = Workshop(key, rows)
            self.assertEqual(shop.book, replay.book)
            self.assertEqual(shop.last, replay.last)
            self.assertEqual(rows, [{k: str(v) for k, v in r.items()} for r in shop.audit])
            self.assertGreater(len(rows), 0)
            self.assertEqual(summary["visits"], len(rows))
            self.assertEqual(len(visits.read(folder / "daily.csv")), 3)
            compare(direct, restore_person(folder / "day229.npz", replay))


if __name__ == "__main__":
    unittest.main()
