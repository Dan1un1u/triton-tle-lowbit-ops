"""CPU-only optional checks for M194. No model files or accelerator needed."""
from itertools import permutations
import unittest
import numpy as np
from ffn_census import totals,upper,Census


class TestGeometry(unittest.TestCase):
    def test_upper(self):
        # Maximize sum of per-quartet minima. Pad repeat to a full 64.
        v=np.array([1,5,4,6,4,2,7,9])
        best=max(min(x[:4])+min(x[4:]) for x in permutations(v))*4
        self.assertEqual(upper(np.pad(v,(0,56)))[1],best)
        rng=np.random.default_rng(194)
        a=rng.random((4,31,128))<.93
        for row,counts in zip(a,totals(a)):
            self.assertTrue(np.all(np.array(counts)<=upper(row.sum(0))))

    def test_record(self):
        # Emulate 127x48 rows by broadcast. No per-token record is needed.
        row=np.zeros((1,1,7776),dtype=np.int32)
        row[0,0,3649:3657]=np.arange(8)
        v=row[0,0,3665:6737].view(np.uint16).reshape(8,768)
        v[:,0::2]=0x3f80
        x=row[0,0,3072:3584].view(np.int8)
        x[::2]=1
        a=Census()
        a.n=7
        b=np.broadcast_to(row,(127,48,7776))
        r=a.observe(b)
        self.assertEqual(r["peak_zero"],0)
        self.assertEqual(r["down"][0],[127*8*384,0,0,0,0,0])
        q=a.observe(b)
        self.assertEqual(q["down_sorted"][17],[127*8*384]*6)
        self.assertEqual(q["gate_sorted"][3],[127*1024]*6)


if __name__=="__main__":
    unittest.main()
