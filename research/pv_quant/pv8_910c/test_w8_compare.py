"""W8A8 denominator, sign and integer count regression tests."""
import unittest

import w8_compare as w


class ReportTest(unittest.TestCase):
    def test_item_diff(self):
        good = w.outcome(5,3,4,[20.], [[-30.], [40.]], 2,1)
        self.assertEqual(good["candidate_correct"], 4)
        for wrong in (
            (5,3,4,[-20.], [[-30.], [40.]], 2,1),
            (5,3,4,[20.], [[-30.], [40.]], 1,2),
            (5,3,4,[20.], [[40.], [-30.]], 2,1),
        ):
            with self.assertRaises(AssertionError):
                w.outcome(*wrong)

    def test_native_and_local_are_different(self):
        rows=[]
        for i in range(6):
            def score(n):
                return [int(i<n), int(i<n), 1]
            rows.append({"cluster":str(i//2), "scores":{
                "bf16":score(6), "native":score(5),
                "stock_c8":score(2), "stock_pv":score(2),
                "dev_c8":score(3), "dev_pv":score(4),
            }})
        s=w.panel.scoring(rows)
        self.assertEqual(s["groups"],3)
        self.assertEqual(w.paired(s,"native","dev_pv")["lost"],1)
        self.assertEqual(w.paired(s,"dev_c8","dev_pv")["gained"],1)
        self.assertEqual(w.paired(s,"native","stock_pv")["lost"],3)


if __name__ == "__main__":
    unittest.main()
