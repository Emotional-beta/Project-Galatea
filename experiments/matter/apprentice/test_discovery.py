"""Observation boundaries, learning controls and panel recall."""
from collections import Counter
from itertools import product
import unittest
from unittest.mock import patch

from visits import event, new_trial, stream
from exam import swap_outcomes
from freeplay import PanelWorkshop
from mind import Event, Feel, Model, Move, Sight, unseen
from panel_study import evidence, objective
from sequence import Command, Edge, Routes, View, mispair
import numpy as np


class DiscoveryTests(unittest.TestCase):
    def test_event_reads_only_visible_fields(self):
        memory, audit = new_trial(1000, 0, [])

        class VisibleOnly(dict):
            def __getitem__(self, field):
                if field in {"k", "a", "b", "seed", "links"}:
                    raise AssertionError(field)
                return super().__getitem__(field)

            def get(self, field, default=None):
                return self[field] if field in self else default

        row = VisibleOnly({k: str(v) for k, v in audit.items()})
        self.assertEqual(event(row), memory)
        self.assertEqual(event({k: row[k] for part in memory for k in part._fields}), memory)

    def test_joint_distribution(self):
        sight = Sight(12, 3, 0, 1, 0)
        moves = [Move(0, 2, 20, 3, 15), Move(1, 1, 2, 8, 5)]
        empty = Model([]).predict(sight, moves)
        np.testing.assert_allclose(empty, np.full((2, 2, 4), 1 / 8))
        book = [Event(sight, moves[0], Feel(1, 3)), Event(sight, moves[1], Feel(0, 0))]
        pred = Model(book).predict(sight, moves)
        self.assertEqual(pred.shape, (2, 2, 4))
        self.assertTrue((pred >= 0).all())
        np.testing.assert_allclose(pred.sum(axis=(1, 2)), 1)
        for i, e in enumerate(book):
            self.assertGreater(pred[i][e.feel], pred[1 - i][e.feel])

    def test_unseen_excludes_both_replays(self):
        old = Sight(12, 3, 0, 1, 0)
        absolute = Move(1, 2, 8, 4, 10)
        relative = Move(1, 6, 8, 8, 10)
        novel = relative._replace(power2=11)
        book = [Event(old, absolute, Feel(0, 0))]
        with patch("mind.random_moves", return_value=np.array([absolute, relative, novel])):
            result = unseen(old._replace(line=7), book, stream(1), count=1)
        np.testing.assert_array_equal(result, [novel])

    def test_swap_within_visible_groups(self):
        book = [Event(Sight(12, 3 + 2*i, a, b, texture), Move(turn, i, 4, i, 5),
                      Feel(a ^ b ^ texture ^ turn, i))
                for a, b, texture, turn in product(range(2), repeat=4) for i in range(4)]
        swapped = swap_outcomes(book, stream(21, 1000))
        self.assertNotEqual(book, swapped)
        self.assertEqual([e[:2] for e in book], [e[:2] for e in swapped])

        def counts(rows):
            return Counter((e.sight[2:], e.move.turn, e.feel) for e in rows)

        self.assertEqual(counts(book), counts(swapped))

    def test_mispair_per_view(self):
        states = [View(0, 1, turned, 0, 0, 0) for turned in range(2)]
        episodes = [[Edge(s, Command(i, i - 2, 10), s._replace(light=1, hand=i))
                     for i in range(4)] for s in states]
        shuffled = mispair(episodes, stream(44, 2000))
        self.assertNotEqual(episodes, shuffled)

        def counts(rows, field):
            return Counter((e.before, getattr(e, field)) for ep in rows for e in ep)

        for field in ("move", "after"):
            self.assertEqual(counts(episodes, field), counts(shuffled, field))

    def test_routes_combine_separate_visits(self):
        start = View(0, 1, 0, 0, 0, 0)
        middle = start._replace(warm=1, light=1, hand=3)
        finish = middle._replace(warm=0)
        first, second = Command(3, -1, 20), Command(1, 2, 4)
        episodes = [[Edge(start, Command(0, 0, 1), start), Edge(start, first, middle)],
                    [Edge(middle, second, finish)]]
        policy = Routes(episodes).plan(objective("firm"), 2)
        self.assertNotIn((start, 1), policy)
        path = (policy[start, 2], policy[middle, 1])
        self.assertEqual(path, (first, second))
        moves, buttons = evidence(episodes)
        self.assertNotIn(path, moves)
        self.assertNotIn(tuple(m.button for m in path), buttons)

    def test_panel_resume(self):
        from panel_life import START, life

        base = START * life.DAY
        direct = PanelWorkshop(2000, [])
        for offset, site in [(0, 2), (5, 1), (9, 2)]:
            direct(base + offset, site)
            row = direct.audit[-1]
            self.assertEqual((row["tick"], row["site"]), (base + offset, site))
        history = [{k: str(v) for k, v in row.items()} for row in direct.audit]
        restored = PanelWorkshop(2000, history)
        self.assertEqual(restored.book, direct.book)
        self.assertEqual(restored.last, direct.last)
        self.assertEqual(restored.explorer.counts.keys(), direct.explorer.counts.keys())
        for view, counts in direct.explorer.counts.items():
            np.testing.assert_array_equal(restored.explorer.counts[view], counts)
        for offset, site in [(15, 1), (21, 3), (24, 2), (31, 0)]:
            self.assertEqual(restored(base + offset, site), direct(base + offset, site))
        self.assertEqual(restored.audit, direct.audit[len(history):])
        self.assertEqual(restored.book, direct.book)
        self.assertEqual(restored.last, direct.last)


if __name__ == "__main__":
    unittest.main()
