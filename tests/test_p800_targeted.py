"""Check physical risk-bit decoding without loading an XPU or a vLLM plugin."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"src/lowbit_ops/backends/kunlun_p800/prefill/pv_row_plan.py"
SPEC=importlib.util.spec_from_file_location("tested_p800_row_plan",SRC)
row=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(row)


def encode(locations):
    flags={}
    field=np.zeros((16,4,8,8,64),dtype=np.uint8)
    for tok,h in locations:
        w=tok//512*512
        field[tok//512,h//8,tok//64%8,h%8,tok%64]=1
        flags.setdefault(w,set()).add((h,tok%512//128))
    plan=tuple((k,tuple(sorted(v))) for k,v in sorted(flags.items()))
    words=np.packbits(field,axis=-1,bitorder="little").reshape(512,-1).view(np.int32)
    return words,plan


class RowPlan(unittest.TestCase):
    def check_rows(self,locations):
        words,plan=encode(locations)
        (heads,indices,valid),rows=row.make_plan(words,plan)
        expected=sorted(set(t*32+h for t,h in locations))
        self.assertEqual(sorted(rows.tolist()),expected)
        self.assertEqual(len(heads),len(indices))
        self.assertEqual(valid.sum(),len(expected))
        merged=[]
        for h,a,n in zip(heads,indices,valid):
            self.assertTrue(1<=n<=128)
            self.assertTrue((a%32//8==h).all())
            self.assertTrue((a[n:]==a[n-1]).all())
            merged.extend(a[:n].tolist())
        self.assertEqual(sorted(merged),expected)

    def test_slot_boundaries(self):
        self.check_rows([(t,h) for t in (0,15,31,32,63,64,127,128,255,511,512,513,
                                          1023,2048,4096,8189,8191) for h in range(32)])

    def test_single_bit_each_kv_head(self):
        self.check_rows([(0,0),(1535,15),(2048,16),(8191,31)])

    def test_random_duplicates_scatter_once(self):
        rng=np.random.RandomState(44)
        pts=list(zip(rng.randint(8192,size=4096),rng.randint(32,size=4096)))
        self.check_rows(pts+pts[:10])

    def test_window_consistency(self):
        words,plan=encode([(500,31)])
        self.assertRaises(ValueError,row.make_plan,words,())
        self.assertRaises(ValueError,row.make_plan,words,((0,((31,2),)),))
        self.assertRaises(ValueError,row.make_plan,words[:,:15],plan)
        self.assertRaises(ValueError,row.make_plan,words.astype(np.int64),plan)
        self.assertRaises(ValueError,row.make_plan,np.zeros_like(words),plan)

    def test_padding_and_exact_capacity(self):
        self.check_rows([(t,h) for h,n in [(0,1),(8,127),(16,128),(24,129)] for t in range(n)])


if __name__=='__main__':
    unittest.main()
