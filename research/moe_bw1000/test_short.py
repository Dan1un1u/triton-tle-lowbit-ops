import unittest
import ffn_hcu_short as h


class ShortTests(unittest.TestCase):
    def test_slots(self):
        for name in ("gate","down"):
            n=h.SIGNATURE[name][-1]
            for d in (1,2,4):
                rows=h.ring(n,d)
                self.assertEqual([a for a,_,_ in rows if a is not None],list(range(d-1,n-1)))
                self.assertEqual([s for _,s,_ in rows],[j%d for j in range(n-1)])
                self.assertEqual(max(x for _,_,x in rows),3*(d-1))
                self.assertEqual(rows[-1],(n-2 if d==1 else None,(n-2)%d,0))
            for mac in (8,16):
                groups=[set(h.remap(name,mac,b).values())for b in range(1,4)]
                self.assertEqual(len(set.union(*groups)),3*(8+mac//8))
                self.assertLess(max(set.union(*groups)),h.SIGNATURE[name][2]+(12 if name=="gate" else 48))

    def test_reject(self):
        with self.assertRaises(AssertionError):
            h.ring(12,3)
        with self.assertRaises(AssertionError):
            h.process(["v_stale"],"gate",16,2,0)

    def test_sites(self):
        from column_review import locations
        for rows in (32,64,128):
            self.assertEqual(locations(rows,True),locations(rows,False))


if __name__=="__main__":
    unittest.main()
