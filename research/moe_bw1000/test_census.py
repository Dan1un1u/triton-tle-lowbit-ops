"""CPU-only optional checks for M194. No model files or accelerator needed."""
from itertools import combinations, permutations, product
import unittest
import numpy as np
from ffn_census import totals,upper,Census


class TestGeometry(unittest.TestCase):
    def test_minimum_is_taken_before_summing_experts(self):
        from common_zero_review import check_aggregate
        from ffn_common_zeros import score
        rng=np.random.default_rng(8403)
        items=[]
        zeros=0
        for shape,p in (((21,64),.085),((123,64),.28),((3,64),.025)):
            x=rng.uniform(size=shape)<p
            items.append(score(x[:0],x))
            zeros+=int(x.sum())
        v=np.sum(items,axis=0)
        for row in v:check_aggregate(row.tolist(),zeros)
        # Unit 1 is pair limited (4<8). Unit 2 is row limited (4<8).
        check_aggregate([0,4,8,16,12,12,8],16)
        for bad in (4,16):
            with self.assertRaises(AssertionError):check_aggregate([0,4,4,16,12,12,bad],16)

    def test_pair_capacity(self):
        from ffn_common_zeros import fill,score
        for caps in ([4,3,1,1],[8,3,3,2,1],[4,1],[0],[3,0,0]):
            for pairs in range(25):
                best=max(sum(v) for v in product(*(range(c+1) for c in caps))
                         if sum(i*x for i,x in enumerate(v))<=pairs)
                self.assertEqual(fill(caps,pairs),best)
        rng=np.random.default_rng(203)
        for _ in range(30):
            z=rng.uniform(size=(13,8))<.55
            def count(t):
                other=sorted(set(range(8))-set(t))
                return 4*(z[:,t].all(1).sum()+z[:,other].all(1).sum())
            best=max(count(list(t)) for t in combinations(range(8),4))
            a=np.pad(z,((0,0),(0,56)))
            r=score(a[:0],a)
            self.assertGreaterEqual(r[0,-1],best)
            self.assertLessEqual(r[0,-1],r[0,3])
            self.assertEqual(int(r[1:].sum()),0)

    def test_collision_examples(self):
        from ffn_common_zeros import row_pairs,score
        a=np.zeros((10,64),dtype=np.bool_)
        for i in range(10): a[i,i:i+4]=True
        # No group of four can skip any two rows.
        self.assertEqual(row_pairs(a)[4:].sum(),0)
        r=score(a,a)
        self.assertLessEqual(r[0,-1],16*4)
        self.assertTrue((score(a,a[:0])==0).all())
        # Four independent zero patterns, with interleaved members.
        profile=np.arange(64)%4
        z=np.arange(4)[:,None]==profile
        self.assertEqual(score(z,z)[1].tolist(),[0,0,64,64,64,64,64])
        self.assertTrue((score(~np.zeros_like(z),~np.zeros_like(z))==256).all())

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
