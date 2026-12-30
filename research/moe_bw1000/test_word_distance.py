import random
import unittest
import ffn_word_distance as q


class DistanceTests(unittest.TestCase):
    def test_threshold(self):
        self.assertLess(q.certify()["perturbed_upper"],.5)

    def test_all_distances_both_signs(self):
        for h in (0,1,127,128,1152,16384,32639):
            for d in range(min(1027,h+1)):
                row=[h]+[h-d|(k%2)<<15 for k in range(1,16)]
                r=q.receive(q.send(row))
                self.assertEqual(r[0],h)
                for k in range(1,16):
                    self.assertEqual(r[k],(h-min(d,1023))|((k%2)<<15))

    def test_row_scale_code(self):
        rnd=random.Random(238)
        for _ in range(768):
            row=[rnd.randrange(32640)|(rnd.getrandbits(1)<<15) for _ in range(64)]
            maximum=max(v&32767 for v in row)
            vals=[w for j in range(0,64,16) for w in q.receive(q.send(row[j:j+16]))]
            self.assertEqual(maximum,max(w&32767 for w in vals))
            for w,v in zip(row,vals):
                self.assertEqual(v>>15,w>>15)
                if v!=w:
                    for s in (v,w):
                        self.assertLess(254*q.value(s&32767),q.value(maximum))

    def test_bad(self):
        with self.assertRaises(AssertionError):q.send([0x7f80]*16)
        with self.assertRaises(AssertionError):q.send([0xffff]*16)


if __name__=="__main__":unittest.main()
