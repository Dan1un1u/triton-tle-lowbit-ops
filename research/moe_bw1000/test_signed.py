"""Analysis-only tests. The exhaustive FP32 device grid is mandatory too."""
import unittest
import ffn_hcu_signed as h


def fixture():
    # Two adjacent scalar multiplies and a correction for each pair.
    seq=["s_mov_b32 s6, 0x1f800000","s_mov_b32 s7, s6","v_mov_b64_e32 v[51:52], s[6:7]"]
    for _ in range(16):
        seq.extend([
            "v_mul_f32_e32 v57, 0x1f800000, v31","v_mul_f32_e32 v58, 0x1f800000, v32",
            "v_rcp_f32 v57, v57","v_rcp_f32 v58, v58",
            "v_pk_mul_f32 v[57:58], v[57:58], v[51:52]",
            "v_sub_f32_e32 v74, 0, v58","v_sub_f32_e32 v73, 0, v57",
            "v_pk_fma_f32 v[31:32], v[73:74], v[31:32], v[49:50]",
            "v_pk_fma_f32 v[31:32], v[31:32], v[57:58], v[57:58]",
            "v_cmp_neq_f32_e32 vcc, 0, v58","v_cndmask_b32_e32 v32, 0, v32, vcc",
            "v_cmp_neq_f32_e32 vcc, 0, v57","v_cndmask_b32_e32 v31, 0, v31, vcc"])
    return seq


class SignedTests(unittest.TestCase):
    def test_edits(self):
        for k,n in dict(negative=64,guard=32,pairmul=16,both=78).items():
            ins,meta=h.patch(fixture(),*h.SWITCHES[k])
            self.assertEqual(sum(1-len(r.splitlines()) for r in ins),n)
            if k in ("negative","both"):
                self.assertIn("v_pk_fma_f32 v[31:32], v[57:58], v[31:32], v[49:50]",ins)
                self.assertEqual(sum("v_sub_f32" in r for r in ins),0)
                self.assertTrue(any("-v32" in r for r in ins))

    def test_rejects_missing_dependencies(self):
        for before,after in ((4,"v_mul_f32_e32 v58, 0x1f800000, v31"),
                             (10,"v_pk_fma_f32 v[31:32], v[73:74], v[32:33], v[49:50]")):
            code=fixture()
            code[before]=after
            with self.assertRaises(AssertionError): h.patch(code,True,True,True)
        with self.assertRaises(AssertionError): h.parsed("\tv_mmac\n\tv_mul_f32_e32 v57, 1, v31\n")


if __name__=="__main__": unittest.main()
