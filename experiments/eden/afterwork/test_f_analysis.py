import unittest

import numpy as np
import f_analysis as f


def example():
    ids = np.array([3,4,1,2])
    mate = np.array([1,0,3,2])
    slot = np.array([[1,1,1],[2,2,2],[1,-1,-1],[0,-1,-1]])
    seen = slot>=0
    z = dict(ids=ids, mate=mate, slot=slot, cue=5-slot[mate], seen=seen, free=seen,
             table_side=np.array([-1,1,1,-1]), near=seen & (slot!=1),
             stowed=np.tile([True,False,False],(4,1)), remaining=np.tile([48,2,0],(4,1)))
    low = [.125,.125,.125,.25,0,.375]
    high = [.125,.125,.5,.125,0,.125]
    right = [.125,.25,.125,.25,0,.25]
    log = dict(ids=ids, i=np.array([0,2,0,0]), j=np.array([0,0,1,2]),
               p=np.array([low,high,right,low]), base=np.array([high,low,low,low]),
               absent=np.array([low,high,right,low]),u=np.array([.5,.5,.3,.125]))
    intent = np.full_like(slot,-1)
    intent[log['i'], log['j']] = [3,2,1,0]
    z.update(intent=intent, hidden=intent.copy(), device=intent.copy())
    return z, log


class DoorTests(unittest.TestCase):
    def test_familiar_minus_control(self):
        z, log = example()
        out = f.measure(z, log)
        stored = out['stowed','new','question']
        np.testing.assert_array_equal(stored['stay_p_diff'], [.375,0,-.375,0])
        np.testing.assert_array_equal(stored['stay_actual_diff'], [1,0,-1,0])
        np.testing.assert_array_equal(stored['stay_only_familiar'], [1,0,0,0])
        np.testing.assert_array_equal(stored['stay_only_control'], [0,0,1,0])
        self.assertEqual(out['all','device','question']['changed'].sum(),0)
        self.assertEqual(out['occupied','familiar','question']['aisle_actual'].sum(),1)
        self.assertEqual(out['available','familiar','question']['table_actual'].sum(),1)
        self.assertEqual(out['all','coverage','history']['zero'].sum(),2)
        self.assertEqual(out['all','new','exposed']['stay_negative'].sum(),1)

    def test_quartet_and_no_events(self):
        z, log = example()
        z['stowed'][:] = False
        out = f.measure(z, log)
        keys, _, block = f.quartet(z['ids'], z['mate'], out)
        self.assertEqual(len(block),1)
        rows = list(f.summary('test',[3*block],keys,20,1))
        for row in rows:
            if row['metric']=='stay_p_diff' and row['control']=='new':
                if row['subset']=='all':
                    self.assertEqual(row['n'],12)
                    self.assertEqual(row['upper'],row['lower'])
                if row['subset']=='stowed':
                    self.assertEqual((row['n'],row['mean'],row['sparse']),(0,'',1))
        z['seen'][:] = False
        for key in ('p','base','absent','u','i','j'):
            log[key] = log[key][:0]
        out = f.measure(z,log)
        self.assertEqual(out['all','coverage','history']['zero'].sum(),4)

    def test_missing_fork(self):
        z, log = example()
        z['free'] = z['free'].copy()
        z['free'][0,0] = False
        with self.assertRaises(AssertionError):
            f.measure(z, log)


if __name__ == '__main__':
    unittest.main()
