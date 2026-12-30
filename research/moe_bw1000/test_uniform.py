import unittest
from ffn_hcu_uniform import plan,reserve,static_mmac


class ScheduleTest(unittest.TestCase):
    def test_address_trace(self):
        for n in (12,32):
            want=[(j*64,(j-1)*1024) for j in range(1,n)]
            for d in (2,4):
                for uniform in (False,True):
                    self.assertEqual(plan(n,d,uniform),want)
        with self.assertRaises(AssertionError):
            plan(32,8)
        self.assertEqual(static_mmac("gate","both"),176)
        self.assertEqual(static_mmac("down","uniform"),304)

    def test_partial_register_annotations(self):
        with self.assertRaises(AssertionError):
            reserve(".amdhsa_next_free_sgpr 34\n.sgpr_count: 36\n",34)


if __name__=="__main__":
    unittest.main()
