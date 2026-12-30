"""No GPU or numeric library is required to check the rounding argument."""
import struct
import unittest
import ffn_step_proof as p


def f32(v):
    return struct.unpack("f",struct.pack("f",v))[0]


def bits(v):
    return struct.unpack("I",struct.pack("f",v))[0]


class Contract(unittest.TestCase):
    def test_changed_halves(self):
        self.assertEqual(p.prove()["downward"],[145,146,147,148,149,176,177,178,179,209])

    def test_ieee_after_storing_step(self):
        for a in range(128,256):
            r=f32(a*f32(1/127))
            self.assertEqual(p.steps(a),round(r*2**23))
            for b,d in p.words(a):
                q=round(f32((b*2.**-d)/r))
                self.assertEqual(q,p.quotient(b,d,p.steps(a)))

    def test_step_and_inverse_across_exponents(self):
        for w in range(128*p.LO,128*p.HI):
            peak=struct.unpack("f",struct.pack("I",w<<16))[0]
            s=f32(peak*f32(1/127))
            multiplier=bits(1/s)+p.correction_bits(bits(s))
            p.check(w,bits(s),multiplier)

    def test_unsafe_direction_fails(self):
        a=145
        s=f32(a*f32(1/127))
        with self.assertRaises(AssertionError):
            p.check(134*128+a-128,bits(s),bits(1/s)+16)

    def test_power_of_two_requires_no_bias(self):
        a=254
        s=f32(a*f32(1/127))
        with self.assertRaises(AssertionError):
            p.check(134*128+a-128,bits(s),bits(1/s)-1)


if __name__=="__main__":
    unittest.main()
