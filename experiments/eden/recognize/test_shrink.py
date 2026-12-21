import unittest
from e_shrink import np,predictions


class Shrink(unittest.TestCase):
    def test_direction_collision_and_depth(self):
        # One distinguishable, one collision. Both have equal training and test counts.
        def data(patterns):
            z = dict(marks=np.array(patterns),home=np.array([1,0]),guest=np.array([0,1]))
            z['condition'] = np.tile([0,1,0,1,0,1,0,1],(2,1))
            z['mark'] = np.where(z['condition']==0,z['marks'][z['home'],None],
                                 z['marks'][z['guest'],None])
            z['scene'] = np.tile([1,1,1,1,1,1,1,0],(2,1))
            z['tick'] = np.tile(np.arange(8),(2,1))
            z['y'] = 1-z['condition']
            return z
        ix,masks,sub = predictions(data([1,5]),4)
        self.assertTrue((masks['average_gain']>0).all())
        self.assertEqual(sub['depth'].sum(),4)
        self.assertEqual(sub['all'].sum(),8)
        _,losses,subset = predictions(data([7,7]),4)
        self.assertTrue((losses['average_gain']==0).all())
        self.assertEqual(subset['same'].sum(),8)

if __name__=='__main__':
    unittest.main()
