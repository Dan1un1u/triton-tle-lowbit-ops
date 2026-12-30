from hashlib import sha256
import unittest
from ffn_hcu_blend import BLENDS,CONTROL,CASES,HOT,static_mmac,count,splice
from ffn_hcu_short import VARIANTS as SHORT
from ffn_hcu_signed import SWITCHES


class Combination(unittest.TestCase):
    def test_joins(self):
        label=".LBB0_12:"
        before="shapes32and64"
        after="K64main"
        swapped="K64new"
        old=before+label+after
        head,meta=splice(before+label+swapped,"new"+label+after,old,label)
        self.assertEqual(head,"new"+label+swapped)
        self.assertEqual(meta["body"],sha256(swapped.encode()).hexdigest())
        for first,other in (("bad","new"+label+after),(before,"new"+label+"wrong")):
            with self.assertRaises(AssertionError):
                splice(first+label+swapped,other,old,label)

    def test_contract(self):
        self.assertEqual(len(CASES),len(set(CASES)))
        self.assertEqual(len(BLENDS),len(set(BLENDS.values())))
        for name in ("gate","down"):
            for k in CONTROL:self.assertEqual(static_mmac(name,k),count(name,k))
            for k,(addr,wide,correction,sg,sd) in BLENDS.items():
                tail=sg if name=="gate" else sd
                self.assertTrue(correction is None or correction in SWITCHES)
                self.assertTrue(tail is None or tail in SHORT)
                self.assertGreaterEqual(static_mmac(name,k),count(name,HOT[name]))


if __name__=="__main__":unittest.main()
