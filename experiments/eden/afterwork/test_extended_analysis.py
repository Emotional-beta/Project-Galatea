import unittest
import extended_analysis as a
from extended_analysis import np


def fixture():
    codes = np.array([2,5,5,2,2,5])
    p = np.eye(6)[codes]
    raw = np.ones((6,2,6),int)
    raw[1,1] = 0
    return dict(ids=np.arange(4),group=np.zeros(4,int),marks=np.arange(4),
                home=np.array([1,0,3,2]),guest=np.array([2,3,0,1]),
                table_side=np.array([-1,1,1,-1]),i=np.zeros(6,int),
                tick=a.MID+np.array([-10,-9,-8,-7,0,1]),
                condition=np.array([0,1,0,1,0,1]),action=codes,next_inside=codes!=2,
                visit=np.array([0,1,1,1,2,3]),cue=np.zeros(6,int),
                switched=np.array([0,0,0,1,0,0],bool),stowed=np.ones(6,bool),
                p=p,swapped=np.eye(6)[np.where(codes==2,5,2)],u=np.full(6,.5),raw_counts=raw)


class ExtensionTests(unittest.TestCase):
    def test_balance_and_transfer(self):
        z = fixture()
        valid = ~z['switched']
        h = a.histories(z,valid,np.zeros(4,bool))
        # Two of three home actions and two guest actions, only one depth.
        self.assertAlmostEqual(h['absolute'][0], .5/8/2)
        self.assertAlmostEqual(h['repeat_same'][0],.5)
        self.assertAlmostEqual(h['repeat_product'][0], (.5/7)**2/2)
        self.assertTrue((h['absolute'][1:]==0).all())
        z['cue'][4:] = 3
        z['action'][4:] = [5,2]
        h = a.histories(z,valid,np.zeros(4,bool))
        self.assertEqual(h['transfer_opposite'][0],.5)
        self.assertEqual(h['depth_opposite'][0],1)
        self.assertEqual(h['repeat_zero'][0],1)
        h = a.histories(z,valid,np.ones(4,bool))
        self.assertEqual(h['absolute'].sum(),0)

    def test_visit_and_controls(self):
        z = fixture()
        person, out = a.doorway(z,'texture')
        self.assertEqual(person['all_n'][0],5)
        self.assertEqual(person['first_n'][0],3)
        self.assertEqual(person['first_known_n'][0],2)
        self.assertEqual(out['texture_first','swap','question']['stay_changed'].sum(),3)
        pooled = dict(z,swapped=z['p'])
        (_,_,measures),keys,block = a.compare(z,pooled)
        self.assertEqual(block.shape,(1,len(keys)))
        self.assertEqual(measures['diff_absolute'].sum(),0)
        self.assertEqual(measures['pooled_first_changed'].sum(),0)
        z['next_inside'][0] = True
        with self.assertRaises(AssertionError):
            a.doorway(z,'texture')

    def test_empty(self):
        z = fixture()
        z['switched'][:] = True
        h, out = a.doorway(z,'texture')
        self.assertEqual(h['matched'].sum(),0)
        self.assertEqual(out['texture_first','coverage','history']['zero'].sum(),4)


if __name__=='__main__':
    unittest.main()
