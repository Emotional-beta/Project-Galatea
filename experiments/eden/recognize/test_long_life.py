"""Check short independent visits without writing to the experiment output."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from long_life import (np, E, D, DAY, ORIGIN, FILES, EVENT_FIELDS, readnp, token,
                       merge_events, segment, complete, save, digest)


class LongLifeTest(unittest.TestCase):
    def test_padding(self):
        def part(ticks):
            rows = np.array(ticks, 'i4')
            data = {k: np.arange(3) for k in ('ids','marks','home','guest','group','excluded')}
            data['tick'] = rows
            for k in EVENT_FIELDS[1:]:
                data[k] = np.where(rows >= 0, rows % 2, -1).astype('i1')
            return data
        empty = part([[],[],[]])
        a = part([[1,3],[2,-1],[-1,-1]])
        b = part([[4,-1],[4,5],[-1,-1]])
        merged = merge_events([a, empty, b])
        np.testing.assert_array_equal(merged['tick'], [[1,3,4],[2,4,5],[-1,-1,-1]])
        np.testing.assert_array_equal(merged['y'], [[1,1,0],[0,0,1],[-1,-1,-1]])
        np.testing.assert_array_equal(merged['excluded'], [0,3,6])
        self.assertEqual(merge_events([empty, empty])['tick'].shape, (3,0))

    def test_day_boundary(self):
        seed, arm = 12908, 'stable'
        name = token(seed, arm)
        with TemporaryDirectory() as tmp:
            x, y, full = (Path(tmp)/k for k in ('one','two','whole'))
            first = segment(seed, arm, D, x, DAY, ORIGIN)
            second = segment(seed, arm, x, y, DAY, ORIGIN+DAY)
            both = segment(seed, arm, D, full, 2*DAY, ORIGIN)
            merged = merge_events([first, second])
            for key in both:
                np.testing.assert_array_equal(both[key], merged[key], err_msg=key)
            for key in set(FILES)-{'raw','events'}:
                expected = readnp(full/key/name)
                actual = readnp(y/key/name)
                self.assertEqual(actual.keys(), expected.keys())
                for k in expected:
                    np.testing.assert_array_equal(expected[k], actual[k], err_msg=key+'/'+k)
            with np.load(E/'raw'/'guest'/name, allow_pickle=False) as original:
                for j, folder in enumerate((x,y)):
                    raw = readnp(folder/'raw'/name)
                    for key in ('switched','pos','slot','intent','specific','picture','remaining'):
                        np.testing.assert_array_equal(raw[key], original[key][:,j*DAY:(j+1)*DAY])
                    np.testing.assert_array_equal(raw['partner'][:,0], original['partner'][:,j*DAY])
            end = ORIGIN+DAY
            self.assertFalse(complete(x, name, 'plan', end))
            save(x/'complete'/name, parent='plan', tick=end, **{k:digest(x/k/name) for k in FILES})
            self.assertTrue(complete(x, name, 'plan', end))
            self.assertFalse(complete(x, name, 'other', end))
            save(x/'events'/name, **second)
            self.assertFalse(complete(x, name, 'plan', end))
