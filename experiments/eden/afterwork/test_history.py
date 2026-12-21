import unittest
from f_history import np, replay, mix, sample, LEGAL


class PastVision(unittest.TestCase):
    def events(self, middle):
        base = np.array([[.1,.2,.3,.2,0.,.2]])
        action_log = np.zeros((2,6), int)
        z = dict(i=np.zeros(4,int), tick=np.arange(4), condition=np.array([0,0,1,0]),
                 cue=np.full(4,2), switched=np.zeros(4,bool), base=base.repeat(4,0),
                 u=np.array([.2,middle,.43,.34]), p=[], action=[], raw_counts=[])
        for k in range(4):
            mark = z['condition'][k]
            p = mix(base, LEGAL, action_log[mark:mark+1])
            act = sample(p,z['u'][k:k+1])[0]
            z['raw_counts'].append(action_log.copy())
            z['p'].append(p[0])
            z['action'].append(act)
            action_log[mark,act] += 1
        return {k:np.asarray(v) for k,v in z.items()}

    def test_continues_through_equal_old_actions(self):
        z = self.events(.18)
        expected = mix(z['base'][:1], LEGAL, np.array([[0,1,1,0,0,0]]))[0]
        r = replay(z,np.arange(4),0,2,3,expected)
        self.assertEqual([r['edits'],r['earlier'],r['stop_original'],r['stop_alternative']],
                         [2,0,1,2])
        self.assertLess(r['new_stay'],r['old_stay'])

    def test_differed_before_second_event(self):
        z = self.events(.33)
        r = replay(z,np.arange(4),0,2,3,None)
        self.assertEqual([r['stop_tick'],r['edits'],r['earlier'],r['stop_at_edit']],
                         [1,1,1,0])
