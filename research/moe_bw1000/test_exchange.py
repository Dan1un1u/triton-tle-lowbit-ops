import unittest
import ffn_hcu_exchange as t


class ExchangeTests(unittest.TestCase):
    def test_no_alias(self):
        for n in (12,32):
            for first in ("w","x"):
                trace=t.layout(n,first)
                self.assertEqual(len(trace),2*n-1)
                for i in range(1,len(trace)-2):
                    src,dst=trace[i]
                    self.assertEqual(set(src)|set(dst),set(range(3)))
                    self.assertFalse(set(src)&set(dst))
                    if i<len(trace)-3:
                        self.assertEqual(set(src),set(trace[i+1][1]))

    def test_reject_missing_store(self):
        trace=t.layout(32,"w")
        trace[1][1].clear()
        with self.assertRaises(AssertionError):t.check(trace,32)

    def test_reject_stale_version(self):
        trace=t.layout(12,"x")
        trace[1][1][2]=("x",0)
        with self.assertRaises(AssertionError):t.check(trace,12)

    def test_register_budget(self):
        for name in ("gate","down"):
            for key in t.VARIANTS:
                a,mode,prefix,d,n,turns=t.setup(name,key)
                self.assertLessEqual(t.SIGNATURE[name][2]+(d-1)*12+8+4*prefix,192)
                self.assertEqual(turns%d,0)
                self.assertEqual(t.static_mmac(name,key)+32*(turns-d),80+32*(n-1))


if __name__=="__main__":unittest.main()
