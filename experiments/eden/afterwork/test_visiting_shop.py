import unittest

from visiting_shop import VisitingShop, np, mix
from e_life import restore, OUT, DAY, specific, observations, verify
from room import ENTRY
from travel import body_bytes
from workshop import sample


class VisitingShopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, _, cls.eyes, _, _, cls.room = restore(
            12908, 'stable', OUT/'long'/'checkpoints'/'6')

    def body_copy(self):
        return self.body.select(np.arange(len(self.body.ids)))

    def test_retrieval(self):
        for channel in ('texture','pooled'):
            p = self.body_copy()
            anchors = self.room['table_side'] == 1
            p.y.pos[:] = np.where(anchors, ENTRY[0], ENTRY[0]-1)
            p.startE += 80-p.y.energy
            p.y.energy[:] = 80
            p.s[:] = .1
            p.asleep[:] = False
            t = VisitingShop(p, 1, self.eyes, channel, prior=self.room)
            t.texture_habit[:] = 0
            r = np.flatnonzero(anchors)
            t.texture_habit[r,1,5,t.textures[r,0],2] = 12
            t.texture_habit[r,1,2,t.textures[r,0],1] = 100
            t.advance(p)
            verify(p, t)
            log = t.fork_log()
            np.testing.assert_array_equal(log['i'], r)
            counts = log['raw_counts']
            same = t.textures[r,0] == t.textures[r,1]
            self.assertTrue(same.any() and (~same).any())
            np.testing.assert_array_equal(counts[same,0], counts[same,1])
            self.assertTrue((counts[:,0,2] == 12).all())
            self.assertFalse(counts[~same,1].any())
            self.assertFalse(counts[:,:,1].any())
            legal = np.tile([True,True,True,True,False], (len(r),1))
            for field, swap in [('p',0), ('swapped',1)]:
                col = t.condition[r,0]^swap if channel == 'texture' else np.zeros(len(r),int)
                expected = mix(log['base'], legal, counts[np.arange(len(r)),col])
                np.testing.assert_array_equal(log[field], expected)
            np.testing.assert_array_equal(sample(log['p'], log['u']), t.intent[r,0])
            np.testing.assert_array_equal(t.device, t.intent)
            if channel == 'pooled':
                np.testing.assert_array_equal(log['p'], log['swapped'])
            else:
                self.assertTrue((log['p'][~same] != log['swapped'][~same]).any())

    def test_resume_and_switch(self):
        p, q = self.body_copy(), self.body_copy()
        split, end = DAY, DAY+6
        whole = VisitingShop(p, end, self.eyes, 'texture', self.room).advance(p)
        verify(p, whole)
        observations(p.seed, whole)
        first = VisitingShop(q, split, self.eyes, 'texture', self.room).advance(q)
        saved = first.state(q.ids, first.begin, specific(first), self.room)
        eyes = dict(self.eyes, h=first.h)
        new = q.select(np.arange(len(q.ids)))
        second = VisitingShop(q, end-split, eyes, 'texture', saved).advance(q)
        self.assertEqual(body_bytes(p), body_bytes(q))
        for key in ('intent','stowed','partner','switched','slot','remaining','picture'):
            np.testing.assert_array_equal(getattr(whole,key), np.column_stack(
                (getattr(first,key), getattr(second,key))))
        current = second.state(q.ids, second.begin, specific(second), saved)
        for key, value in whole.state(p.ids, whole.begin, specific(whole), self.room).items():
            np.testing.assert_array_equal(current[key], value)

        # Place one table just before its storage expires across the shift.
        a = np.flatnonzero(first.table_side == 1)[0]
        old = first.partner[a,-1]
        guest = second.partner[a,0]
        self.assertNotEqual(old, guest)
        saved['stored'][:] = False
        saved['cool'][:] = 0
        saved['stored'][[a,old]] = True
        saved['cool'][[a,old]] = 3
        saved['pattern'][[a,old]] = 0
        t = VisitingShop(new, 4, eyes, 'pooled', saved).advance(new)
        for i in (a,guest):
            np.testing.assert_array_equal(t.remaining[i], [3,2,1,0])
            np.testing.assert_array_equal(t.stowed[i], [True,True,True,False])
        self.assertFalse(t.stowed[old,0])
