"""Emulate two possible FP32 ratio lowerings on normalized BF16 mantissas.

Each product has at most 8+24 significant bits, so FP64 represents it
exactly. The reference rounds to FP32 before rounding the final integer.
"""
import unittest
import numpy as np


class Ties(unittest.TestCase):
    def test_bias(self):
        bits=np.arange(0x3f80,0x4000,dtype=np.uint32)[:,None]
        peak=(bits<<16).view(np.float32)
        sample=((bits-np.arange(1024,dtype=np.uint32)[None,:])<<16).view(np.float32)
        x=np.concatenate([sample,-sample],axis=1)
        for f,coeff in ((np.float32(127.)/peak,14),(np.float32(127.)*(np.float32(1.)/peak),20)):
            self.assertEqual(np.sum(peak*f<127.),coeff)
            original=np.rint(x*f)
            naive=np.rint(x.astype(np.float64)*f)
            self.assertGreater(np.sum(naive!=original),0)
            w=f.view(np.int32)
            direction=np.where(peak*f<127.,-16,16)
            new=(w+np.where((w&0x7fffff)==0,0,direction)).astype(np.int32).view(np.float32)
            np.testing.assert_array_equal(np.rint(x.astype(np.float64)*new),original)
            self.assertEqual(new[126],f[126])
            self.assertLess(np.max(sample[:,-1:]*new),.5)


if __name__=="__main__":unittest.main()
