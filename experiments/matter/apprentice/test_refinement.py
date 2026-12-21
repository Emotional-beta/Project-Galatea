"""Check that practice promotes consistent readings and stops at the agreed budget."""
import json
import unittest
from unittest.mock import patch
from collections import Counter
from visits import observe
from sequence import Edge, View, Command
from refinement import Practice


def record():
    key=6000
    marks=observe(12,5,1,0,'rows',key)[2:4]
    v=View(*marks,0,0,0,0)
    middle=v._replace(warm=1,light=1,hand=3)
    goal=middle._replace(warm=0)
    steps=[Edge(v,Command(0,0,7),middle),Edge(middle,Command(1,-1,6),goal)]
    return Practice(key,dict(target='013',hit='1',steps=json.dumps(steps)))


class PracticeTest(unittest.TestCase):
    def test_budget_and_ties(self):
        p=record()
        self.assertEqual(len(set(p.arms)),8)
        with patch('refinement.replay',return_value=([],0)):
            counts=[]
            for i in range(32):
                counts.append(p.trial(12,5,1,0,11)[1]['arm'])
                if i in (15,23,31):
                    self.assertEqual(p.winner,0)
            self.assertEqual(sorted(Counter(counts).values()),[2,2,2,2,4,4,8,8])
            with self.assertRaises(ValueError):
                p.trial(12,5,1,0,11)

    def test_keep_a_better_variation(self):
        p=record()
        def controlled(key,commands,*args):
            return [],int(commands==p.arms[6])
        with patch('refinement.replay',side_effect=controlled):
            with self.assertRaises(ValueError):
                p.trial(12,5,0,0,11)
            for i in range(32):
                p.trial(12,5,1,0,11)
            self.assertEqual(p.winner,6)
            self.assertEqual(p.scores[6],8)


if __name__=='__main__':
    unittest.main()
