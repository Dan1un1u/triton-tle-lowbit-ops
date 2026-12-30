"""Independent combinatorial and format checks for the before-peak channel."""
import json
from pathlib import Path
from random import Random
import unittest
from message_width import (pack,unpack,three_words,expand,WIDTHS,LIMIT,ZERO,LO,
                           certificate,codes,width,recover)
from message_width_check import direct_sweep,field_sweep,fragments


class SingleMessage(unittest.TestCase):
    def test_saved_certificate_and_independent_fp32(self):
        evidence=json.loads((Path(__file__).parent/"evidence/m255-cpu.json").read_bytes())
        self.assertEqual(evidence["bound"],json.loads(json.dumps(certificate())))
        self.assertEqual(evidence["oracle"],direct_sweep(111))
        self.assertEqual(evidence["fields"],field_sweep())
        self.assertEqual(evidence["messages"],fragments())

    def test_width_and_alignment(self):
        r=certificate()
        self.assertEqual([width(n) for n in WIDTHS],[16,28,51,96,185,362,715,1420])
        for n in WIDTHS:
            row=r["widths"][n]
            self.assertEqual(width(n),row["lower_bits"])
            self.assertGreater(int(row["distinct_lower_bound"]),1<<(width(n)-1))
            self.assertLessEqual(int(row["distinct_lower_bound"]),1<<width(n))
        self.assertEqual(r["widths"][8]["bytes_per_aligned_message"],{1:12,4:12,8:16,16:16})
        self.assertEqual(r["widths"][32]["bytes_per_aligned_message"][16],48)

    def test_rolling_signatures_against_direct_completions(self):
        # Explicitly form all allowed nearby response vectors for three
        # independently chosen peaks, including two exponent boundaries.
        import numpy as np
        row=codes()
        for m in (0,73,127):
            g=np.arange(1024,dtype=np.int32)[:,None]
            d=np.arange(1025,dtype=np.int32)[None,:]
            table=np.array([list(x) for x in row],dtype=np.uint8)
            q=table[(m+g)&127,np.minimum(1024,g+d)]
            positive=len({v.tobytes() for v in q.T})-1
            self.assertTrue((q[:,1023:]==0).all())
            self.assertIn(2*positive+1,(2043,2045))
            self.assertEqual(int(q[0,0]),127)

    def test_every_peak_word_and_exception_scope(self):
        rng=Random(255)
        for h in range(LIMIT):
            pivot=h%8
            words=[rng.randrange(h+1)|(rng.getrandbits(1)<<15) for _ in range(8)]
            words[pivot]=h|(rng.getrandbits(1)<<15)
            point=three_words(words)
            self.assertEqual(point[2]>>17,h)
            u=expand(point)
            self.assertEqual(u,unpack(pack(words),8))
            global_peak=max(h,LO<<7)
            self.assertEqual(recover(words,global_peak),recover(u,global_peak))
        self.assertEqual(recover([32768,0],0),(0,0))
        for invalid in (LIMIT,0x7fff,0xffff,0x10000,-1):
            with self.assertRaises(ValueError):three_words([invalid]*8)
            with self.assertRaises(ValueError):pack([invalid])
        with self.assertRaises(ValueError):recover([1],1)
        with self.assertRaises(ValueError):recover([32767],LIMIT)
        with self.assertRaises(ValueError):recover([0x4000],0x3f80)
        h=0x3f80
        self.assertEqual(recover([h-ZERO,h-ZERO+1],h),(0,1))


if __name__=="__main__":unittest.main()
