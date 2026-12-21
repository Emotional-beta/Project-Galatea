import unittest

from visits import GuestHall, roster, DAY, np
from d_life import initial, OUT, readnp, token, verify, specific
from room import BASE
from motion import dual


class VisitTest(unittest.TestCase):
    def test_birth_order(self):
        ids = np.array([20, 30, 45, 70, 80, 85, 89, 99])
        side = np.array([1, -1, -1, 1, -1, 1, -1, 1])
        for order in (np.arange(8), np.array([6, 0, 3, 4, 5, 1, 7, 2])):
            home, guest, group = roster(12908, ids[order], side[order])
            np.testing.assert_array_equal(order[home], np.array([1,0,3,2,5,4,7,6])[order])
            np.testing.assert_array_equal(order[guest], np.array([2,3,0,1,7,6,5,4])[order])
            np.testing.assert_array_equal(group, np.repeat([20, 80], 4)[order])

    def test_four_days(self):
        seed, arm = 12908, 'stable'
        p, _, state, _, lamp = initial(seed, arm, OUT)
        prior = readnp(OUT/'room'/token(seed, arm))
        t = GuestHall(p, 4*DAY, state, 'shared', prior=prior)
        original = t.mate.copy()
        t.advance(p)
        verify(p, t)
        np.testing.assert_array_equal(t.mate, original)
        np.testing.assert_array_equal(t.signals()['wiring'], lamp['wiring'])
        np.testing.assert_array_equal(t.condition.sum(1), np.full(len(p.ids), 2*DAY))
        np.testing.assert_array_equal(t.condition[:, 0], t.condition[:, -1])
        self.assertTrue(t.switched[:, [DAY, 3*DAY]].all())
        self.assertFalse(t.switched[:, 2*DAY].any())
        times = np.arange(4*DAY)
        for field in (t.picture, t.remaining, t.condition):
            np.testing.assert_array_equal(field, field[t.partner, times])
        np.testing.assert_array_equal(t.lottery, ~t.lottery[t.partner, times])
        np.testing.assert_array_equal(t.shape[t.seen], t.marks[t.partner[t.seen]])
        np.testing.assert_array_equal(t.cue[t.seen], (5-t.slot[t.partner, times])[t.seen])
        anchors = t.table_side == 1
        changed = t.won | t.won[t.partner, times]
        np.testing.assert_array_equal(t.picture[anchors, 1:],
                                      (t.picture[anchors, :-1]+changed[anchors, :-1]) % 8)
        for k in (0, DAY, 3*DAY):
            pos = np.where(t.before_position[:, k] >= BASE, 12, t.before_position[:, k])
            old = dual(pos, pos, t.trace[:, k, 5] != 13, original, t.side, t.marks, t.enabled)
            np.testing.assert_array_equal(t.view[:, k], old)
        saved = t.state(p.ids, t.begin, specific(t), prior)
        np.testing.assert_array_equal(saved['desk_partner_id'], p.ids[t.partner[:, -1]])
        np.testing.assert_array_equal(t.room_data()['partner'], t.partner)
