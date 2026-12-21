import unittest

import numpy as np

if __package__:
    from .encounters import measure
else:
    from encounters import measure


def reference(begin, geometric, a, b, fa, fb, la, lb, sa, sb):
    """Walk a single pair one tick at a time."""
    seen = [i for i in range(len(a)) if a[i] and b[i]]
    free = {i for i in seen if fa[i] and fb[i]}

    def runs(gap):
        groups = []
        for i in seen:
            if not groups or i - groups[-1][-1] > gap + 1:
                groups.append([])
            groups[-1].append(i)
        return groups

    def days(groups):
        return {(begin + min(free.intersection(group))) // 144 + 1
                for group in groups if free.intersection(group)}

    groups = runs(0)
    valid = [group for group in groups if free.intersection(group)]
    dates = days(valid)
    slept = any(any(sa[x[-1] + 1:y[0]]) and any(sb[x[-1] + 1:y[0]])
                for i, x in enumerate(valid) for y in valid[i + 1:])
    triples = [i for i in free if i + 1 in free and i + 2 in free]
    return dict(
        geometric_ticks=sum(geometric), seen_a_ticks=sum(a), seen_b_ticks=sum(b),
        seen_a_free_ticks=sum(x and y for x, y in zip(a, fa)),
        seen_b_free_ticks=sum(x and y for x, y in zip(b, fb)),
        mutual_ticks=len(seen), mutual_segments=len(groups), free_ticks=len(free),
        valid_segments=len(valid), valid_days=len(dates), repeat_days=len(dates) >= 2,
        repeat_days_gap=len(days(runs(1))) >= 2, first_day=min(dates, default=-1),
        triples=len(triples), first_triple=min(triples, default=-1), repeat_sleep=slept,
        can_leave_ticks=sum(la[i] and lb[i] for i in free),
    )


class EncounterTests(unittest.TestCase):
    def test_midnight(self):
        seen = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1],
                         [1, 1, 0, 0, 1, 1]], dtype=bool)
        yes = np.ones_like(seen)
        free = yes.copy()
        free[0, :2] = False
        actual = measure(367 * 144 - 2, yes, seen, seen, free, yes, yes, yes,
                         ~seen, ~seen)
        for key, values in dict(
            first_day=[368, 367, 367], valid_days=[1, 2, 2],
            repeat_days=[False, True, True], repeat_days_gap=[False, False, True],
            triples=[2, 1, 0], first_triple=[2, 3, -1],
        ).items():
            np.testing.assert_array_equal(actual[key], values, err_msg=key)

    def test_sleep_between_nonadjacent_encounters(self):
        seen = np.array([[1, 0, 1, 0, 1]], dtype=bool)
        sa = np.array([[0, 1, 0, 0, 0]], dtype=bool)
        sb = np.array([[0, 0, 0, 1, 0]], dtype=bool)
        actual = measure(0, seen, seen, seen, seen, seen, seen, seen, sa, sb)
        self.assertTrue(actual["repeat_sleep"][0])
        self.assertFalse(actual["repeat_days"][0])

    def test_reference(self):
        rng = np.random.default_rng(31)
        for steps in (0, 1, 2, 3, 144, 427):
            with self.subTest(steps=steps):
                traces = rng.random((9, 20, steps)) < 0.73
                traces[1, 0] = False
                traces[2, 1] = False
                traces[3, 2] = False
                traces[7] &= ~traces[1]
                traces[8] &= ~traces[2]
                actual = measure(137, *traces)
                expected = [reference(137, *pair) for pair in zip(*traces)]
                for key in expected[0]:
                    np.testing.assert_array_equal(actual[key], [r[key] for r in expected],
                                                  err_msg=key)


if __name__ == "__main__":
    unittest.main()
