"""Host-side checks for the FP16-only stored-step proof."""
import struct
import unittest
from ffn_half_proof import step,certificate,classify,check
from ffn_exact_ratio import nearest


def word(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


class TestHalfProof(unittest.TestCase):
    def test_all_peak_steps(self):
        half=[struct.unpack("<e",struct.pack("<H",v))[0] for v in range(31744)]
        s=[f32(x*f32(1./127.)) for x in half]
        mult=[word(1./(t or 1.))+(0 if word(t)&0xfffff==0 else
                                 -4 if (127*t-a)*(1<<18)>t else 4)
              for a,t in zip(half,s)]
        bits=list(map(word,s))
        self.assertEqual(check(mult,bits)["positive"],31743)
        mult[1]-=8
        with self.assertRaises(AssertionError):
            check(mult,bits)

    def test_boundaries(self):
        self.assertEqual(certificate()["all_signed_pairs"],1007713280)
        for a in range(1024,2048):
            t=step(a)
            for b in (1024,a,2047):
                for d in range(10):
                    if d==0 and b>a:
                        continue
                    expected=nearest(b*127,a<<d)
                    if d==1 and a==b and classify(a)=="down":
                        expected=63
                    # Round x/s to binary32 and then its integer code.
                    x=f32((b<<20)/(t<<d))
                    self.assertEqual(round(x),expected,(a,b,d))


if __name__=="__main__":
    unittest.main()
