"""Small exact checks for the PV interval and representation experiments."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

LAB=Path(__file__).resolve().parents[1]/"research/pv_p800"
with patch.object(sys,"path",[str(LAB),*sys.path]):
    from support_oracle import cuts,quadratic,solve,optimum,THRESHOLD,CAP


def masks(n,kind):
    rows,lengths=cuts(n,kind)
    masks=np.zeros((len(rows),n))
    for mask,(i,j,k,l) in zip(masks,rows):
        mask[i:j]=1
        mask[k:l]=1
    np.testing.assert_array_equal(masks.sum(1),lengths)
    return masks


class PanelSupportTests(unittest.TestCase):
    def test_enumerates_exactly_the_allowed_supports(self):
        for n in range(1,9):
            for kind,b in (("dense",1),("two",2)):
                allowed={r for r in product((0,1),repeat=n) if sum(
                    x==1 and (i==0 or r[i-1]==0) for i,x in enumerate(r))<=b}
                table=masks(n,kind)
                self.assertEqual(set(map(tuple,table)),allowed)
                self.assertEqual(len(table),len(allowed))
        self.assertEqual([len(cuts(n,"legacy")[0])-1 for n in (24,37)],[51,89])

    def test_integral_includes_cross_terms(self):
        rng=np.random.default_rng(375)
        for n in (2,7,24):
            a=rng.normal(size=(3,4,n,n))
            gram=a@a.swapaxes(-1,-2)
            choices=masks(n,"two")
            fast=quadratic(gram,cuts(n,"two")[0])
            direct=((choices@gram)*choices).sum(-1)
            np.testing.assert_allclose(fast,direct,atol=1.e-10)

    def test_envelopes_contain_actual_optimum_and_return_a_feasible_witness(self):
        rng=np.random.default_rng(4198)
        for n in (3,4,5):
            for _ in range(8):
                domains=3
                energy=rng.uniform(.65,1.5,(domains,4))
                # Four KV heads, three normalized output coordinates on nine rows.
                u=rng.normal(scale=.00051,size=(domains,4,9,3,n))
                delta=rng.uniform(-.14,.14,size=(domains,4,9,n))
                assert np.min(delta.clip(max=0).sum(-1))>-1
                def gram(d):
                    a=(u/d[:,:,:,None,None]).reshape(domains,4,-1,n)
                    return a.swapaxes(-1,-2)@a
                low=gram(1+delta.clip(min=0).sum(-1))
                high=gram(1+delta.clip(max=0).sum(-1))
                for kind in ("dense","two"):
                    positions,lengths=cuts(n,kind)
                    p=masks(n,kind)
                    numerator=u@p.T
                    denom=1.+delta@p.T
                    exact=((numerator/denom[:,:,:,None,:])**2).sum((2,3))
                    self.assertTrue((quadratic(low,positions)<=exact+1.e-12).all())
                    self.assertTrue((quadratic(high,positions)>=exact-1.e-12).all())
                    reference=exact/(energy.sum(1)[:,None,None]*THRESHOLD**2)
                    admitted=(exact<=CAP**2*energy[:,:,None]).all(0)
                    target,_=optimum(lengths,reference.transpose(1,2,0),admitted)
                    r=solve(low,high,energy,np.full((domains,4),2048),np.zeros((domains,4)),kind)
                    self.assertLessEqual(r["feasible"],target)
                    self.assertGreaterEqual(r["optimistic"],target)
                    idx=[np.flatnonzero((positions==v).all(1))[0] for v in r["indices"]]
                    self.assertTrue(admitted[np.arange(4),idx].all())
                    self.assertTrue((reference[:,np.arange(4),idx].sum(1)<=1.).all())

    def test_no_lower_bound_from_a_vanishing_denominator_or_too_few_rows(self):
        gram=np.zeros((3,4,3,3))
        counts=np.full((3,4),2048)
        counts[0,2]=1023
        no_positive_lower=np.zeros((3,4))
        no_positive_lower[2,1]=1
        result=solve(gram,gram,np.ones((3,4)),counts,no_positive_lower,"two")
        self.assertEqual(result["optimistic"],9)
        self.assertEqual(result["feasible"],6)


if __name__=="__main__":
    unittest.main()
