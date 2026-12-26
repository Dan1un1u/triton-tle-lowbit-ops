"""Regression tests for signed projections of PV error, independent of XPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

LAB=Path(__file__).resolve().parents[1]/"research"/"pv_p800"


def row(a,b,reference=4.):
    offsets=np.array([[a,0.],[b,0.],[0.,0.2],[0.,0.]])
    gram=offsets@offsets.T
    return dict(gram=gram.tolist(),reference=reference,total_loss=gram.sum(),uncoupled=.1,
                checked=4,row_count=2,affected=2,pair_count=5,nonzero=5,
                erased_pairs=2,erased_mass=.12,exposed_mass=.5,l2=.001,max_head_l2=.002,
                algorithm_l2=.003,max_mass_error=1.e-7)


class SignedContributions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys,"path",[str(LAB),*sys.path]):
            import component_summary
            cls.module=component_summary

    def test_cancellation(self):
        result=self.module.pool([row(1.,-.4)])
        self.assertGreater(result["projection"][0],1.)
        self.assertLess(result["projection"][1],0.)
        self.assertAlmostEqual(sum(result["projection"]),1.)
        self.assertAlmostEqual(result["l2"],(.4/4.)**.5)
        self.assertAlmostEqual(result["affected_l2_terms"],.3)

    def test_reference_weighting(self):
        result=self.module.pool([row(1.,-.4),row(.2,-.2,96.)])
        self.assertAlmostEqual(result["l2"],(.44/100.)**.5)
        self.assertAlmostEqual(result["mass_lost_inside"],.24)
        self.assertAlmostEqual(result["mass_lost_global"],.06)
        self.assertEqual(result["layers"],2)

    def test_inconsistent_total(self):
        data=row(1.,-.4)
        data["total_loss"]+=.1
        with self.assertRaises(AssertionError):
            self.module.pool([data])

    def test_indefinite_gram(self):
        data=row(1.,-.4)
        data["gram"][2][3]=data["gram"][3][2]=.1
        data["total_loss"]+=.2
        with self.assertRaises(AssertionError):
            self.module.pool([data])


if __name__=="__main__":
    unittest.main()
