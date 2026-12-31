"""CPU checks for the stable-order and exponent identities used by moe_fold."""
import unittest
import numpy as np


class Identity(unittest.TestCase):
    def simulate(self, ids):
        # In the dispatcher each worker owns only consecutive source tokens.
        # Confirm each local span against the full stable token permutation.
        ids=ids.reshape(-1)
        self.assertEqual(ids.size,32768*8)
        order=np.argsort(ids,kind="stable")
        starts=np.arange(48)*688*8
        lengths=np.minimum(688*8,ids.size-starts)
        spans=[slice(lo,lo+size) for lo,size in zip(starts,lengths)]
        counts=np.stack([np.bincount(ids[s],minlength=128) for s in spans])
        inclusive=counts.cumsum(axis=1)
        exclusive=inclusive-counts
        self.assertTrue(np.all(((counts+7)&~7).sum(axis=1)<=6400))
        rng=np.random.default_rng(17)
        probs=rng.uniform(0,1,ids.size).astype("f")
        scales=rng.uniform(1.e-4,.1,ids.size).astype("f")
        scales[::257]=0
        expected=scales*probs[order]*np.float32(128)
        original=np.empty_like(expected)
        original[order]=expected
        visits=np.zeros(order.shape,"i")
        for k,s in enumerate(spans):
            offsets=inclusive[:k].sum(0)+exclusive[k:].sum(0)
            # All unused entries are explicitly NaN so a padding leak fails.
            packed=np.full(6400,np.nan,"f")
            backwards=np.full(s.stop-s.start,-1,"i")
            idx=0
            for start,n in zip(offsets,counts[k]):
                if not n:
                    continue
                pos=slice(start,start+n)
                locals_=order[pos]-s.start
                self.assertTrue(((locals_>=0)&(locals_<backwards.size)).all())
                backwards[locals_]=idx+np.arange(n)
                packed[idx:idx+n]=scales[pos]
                visits[pos]+=1
                idx+=(n+7)&~7
            self.assertTrue((backwards>=0).all())
            actual=packed[backwards]*probs[s]*np.float32(128)
            np.testing.assert_array_equal(actual.view("u4"),original[s].view("u4"))
        self.assertTrue((visits==1).all())

    def test_one_group_and_empty_experts(self):
        self.simulate(np.tile(np.array([127,0,26,31,8,79,71,119]),(32768,1)))

    def test_imbalanced(self):
        r=np.random.default_rng(137)
        # One hot expert per token. The other seven differ for each token.
        ids=np.empty((32768,8),dtype="i")
        ids[:,0]=0
        ids[:,1:]=np.argsort(r.random((32768,127)),axis=-1)[:,:7]+1
        self.simulate(ids)

    def test_quantized_power(self):
        # All finite normal exponents, and the zero/subnormal case.
        e=np.arange(255,dtype="i")
        for q in range(2,41):
            shift=np.minimum(28,q+127-e)
            inv=np.maximum(99,e-q)
            np.testing.assert_array_equal(inv,127-shift)
            np.testing.assert_array_equal(254-inv,127+shift)
            np.testing.assert_array_equal((inv<<23).view("f")*((254-inv)<<23).view("f"),np.ones(255,"f"))


if __name__=="__main__":
    unittest.main()
