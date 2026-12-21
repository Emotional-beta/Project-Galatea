import unittest

from g_transfer import CFG, F, OUT, batches, measures, np, paired_curves, readnp, statistics, token


class Transfer(unittest.TestCase):
    def test_archive_and_texture_memory(self):
        name = token(*batches('initial')[0])
        z,g = readnp(F/'assay'/name),readnp(OUT/'assay'/name)
        curves = paired_curves(z,g)
        r,h = g['r'],g['h']
        same = g['mark']==g['other']
        self.assertTrue(same.any() and (~same).any())
        for k in CFG['late_routes']:
            for key in (f'k{k}',f'choice{k}'):
                a,b = curves[key]
                np.testing.assert_array_equal(a,g[key])
                np.testing.assert_array_equal(a[same],b[same])
        # Change only the comparison habit for one ownership history.
        z['memory'][z['textures'][:,0]!=z['textures'][:,1],0,1] = [1000,0]
        alt = paired_curves(z,g)['k3'][1]
        delta = alt!=curves['k3'][1]
        self.assertTrue(delta.any())
        self.assertFalse(delta[(h==1)|same].any())

    def test_pairing_and_recovery(self):
        z = dict(textures=np.array([[2,3],[4,4]]))
        target = np.ones((24,10))
        target[:12,1:] = 0
        target[:3,9] = 1
        other = np.ones_like(target)
        score = statistics(z,{'choice3':(target,other)})
        self.assertEqual(score['separable_gap_choice3_leave_pooled'][0],1)
        self.assertTrue(np.isnan(score['overlap_gap_choice3_drop_block'][0]))
        np.testing.assert_array_equal(score['direct_choice3_back8_block'],[.5,0])
        np.testing.assert_array_equal(score['gap_choice3_unrecovered_contrast'],[-.5,0])
        np.testing.assert_array_equal(score['spill_choice3_no_drop_spread'],1)
        self.assertEqual(dict(measures(target))['unrecovered'].sum(),9)


if __name__=='__main__':
    unittest.main()
