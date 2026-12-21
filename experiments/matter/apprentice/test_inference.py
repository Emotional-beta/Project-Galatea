"""Learning must follow the observed response, even when cue meanings change."""
import unittest
from itertools import product
from sequence import View, Edge, Command, Routes, anonymous
from effects import Effects, questions, strongest, readings
from inquiry import Inquiry
import numpy as np


class InquiryTest(unittest.TestCase):
    def test_discriminating_button_moves_with_the_wiring(self):
        for selected in range(4):
            history=[]
            for a,b in ((0,0),(0,1),(1,0)):
                for button in range(4):
                    start=View(a,b,0,0,0,0)
                    end=start._replace(turned=int(button==selected and b==1))
                    history.append([Edge(start,Command(button,0,6),end)])
            learner=Inquiry(history,12,6)
            u=learner.propose()
            self.assertEqual(u.button,selected)
            self.assertGreater(learner.expected_gain(u),0)
            np.testing.assert_allclose(learner.prob.sum(axis=2),1.)
            weights=learner.weights(u,(1,0,0,0))
            self.assertGreater(weights[0,1],weights[0,0])
            self.assertEqual(learner.weights(u,(1,1,0,3)),learner.weights())

    def test_mixing_changes_only_reference_marks(self):
        x=View(1,0,0,0,0,0)
        y=x._replace(light=1,hand=2)
        movement=Command(1,-1,8)
        history=[[Edge(x,movement,y)]]
        first=Routes(history).plan(lambda s:s.hand==2,2)
        mixed=Routes(history,relevance={(1,0):1.}).plan(lambda s:s.hand==2,2)
        self.assertEqual(first[x,2],mixed[anonymous(x),2])
        self.assertEqual(anonymous(y)[2:],y[2:])


class ProposalTest(unittest.TestCase):
    def test_transfer_changes_but_keep_unaffected_sensation(self):
        # Different episodes. A distinct mark has been seen, but only with warmth.
        a=View(0,1,0,0,0,0)
        b=a._replace(warm=1,light=1,hand=2)
        c=a._replace(warm=1)
        first,second=Command(2,1,9),Command(0,0,5)
        history=[[Edge(a,first,b)],[Edge(a,first,c),Edge(c,second,a)]]
        target=(0,1,2)
        self.assertNotIn(target,readings(history))
        self.assertIn(target,questions(history))
        self.assertNotIn((0,1,3),questions(history))
        model=Effects(history,(0,1))
        np.testing.assert_allclose(model.transition.sum(axis=2),1.)
        t,score,policy=model.plan([target],2)
        self.assertEqual(t,target)
        self.assertGreater(score,0.)
        self.assertEqual(policy[a,2],first)
        self.assertEqual(policy[b,1],second)
        self.assertEqual(Effects(history,(0,1),literal=True).plan([target],2)[1],0.)
        self.assertEqual(model.plan([],2),(None,0.,{}))

    def test_association_follows_data(self):
        for i,j in ((0,1),(0,2),(1,2)):
            history=[]
            for x,y in product(range(2),repeat=2):
                readings=[y,y,y]
                readings[i]=readings[j]=x
                a=View(0,0,0,0,0,0)
                history.append([Edge(a,Command(0,0,1),View(0,0,0,*readings))])
            self.assertEqual(strongest(history),(i,j))
            t=[0]*3
            t[i]=1
            self.assertIn(tuple(t),questions(history))
            model=Effects(history,(0,0),bond=strongest(history))
            self.assertEqual(model.plan([tuple(t)])[1],0.)


if __name__=='__main__':
    unittest.main()
