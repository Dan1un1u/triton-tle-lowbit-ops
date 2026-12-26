"""Exactness and scope of the P800 sample-coverage calculation."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

LAB=Path(__file__).resolve().parents[1]/"research/pv_p800"
with patch.object(sys,"path",[str(LAB),*sys.path]):
    from interval_oracle import optimum,contexts


class OracleTests(unittest.TestCase):
    def test_matches_enumeration_including_zero_weight_and_equal_length(self):
        rng=np.random.default_rng(893)
        for n in range(2,9):
            tuples=np.asarray(list(product(range(n),repeat=4)))
            for d in [1,2,7]:
                for _ in range(6):
                    width=rng.integers(1,7,n)
                    width[0]=0
                    valid=rng.random((4,n))<.72
                    valid[:,0]=True
                    cost=rng.integers(0,15,(4,n,d))/16
                    cost[:,0]=0
                    allowed=valid[np.arange(4),tuples].all(1)
                    legal=(cost[np.arange(4),tuples].sum(1)<=1.).all(1)
                    ref=width[tuples[allowed&legal]].sum(1).max()
                    count,plan=optimum(width,cost,valid)
                    self.assertEqual(count,ref)
                    self.assertTrue(valid[np.arange(4),plan].all())
                    self.assertTrue((cost[np.arange(4),plan].sum(0)<=1.).all())

    def test_incompatible_domain_choices(self):
        # Both domains can take all four options alone, but they need
        # completely different intervals. One shared schedule takes none.
        cost=np.tile(np.array([[0.,0.],[.24,2.],[2.,.24]]),(4,1,1))
        self.assertEqual(optimum([0,7,7],cost)[0],0)
        for i in (0,1):
            self.assertEqual(optimum([0,7,7],cost[:,:,[i]])[0],28)

    def test_true_causal_denominator(self):
        record=contexts([4]*96)
        for ctx in [24576,32768]:
            visible=sum(range(ctx-8192+1,ctx+1))
            self.assertEqual(record[str(ctx)]["panels"],192)
            self.assertAlmostEqual(record[str(ctx)]["coverage"],640*8192/visible)

    def test_invalid_inputs_fail(self):
        for term in (-.1,float("nan"),float("inf")):
            cost=np.zeros((4,2,3))
            cost[1,1,0]=term
            with self.assertRaises(AssertionError):
                optimum([0,1],cost)


if __name__=="__main__":
    unittest.main()
