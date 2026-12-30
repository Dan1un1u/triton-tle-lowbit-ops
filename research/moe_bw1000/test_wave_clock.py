import unittest
from ffn_wave_clock import area,tag


def text():
    header="""_test:
 s_load_dword s0, s[4:5], 0
 s_endpgm
.Lcase:
 s_endpgm
.amdhsa_user_sgpr_count 6
.amdhsa_user_sgpr_kernarg_segment_ptr 1
.amdhsa_system_sgpr_workgroup_id_x 1
.amdhsa_private_segment_fixed_size 0
.amdhsa_group_segment_fixed_size 0
.amdhsa_next_free_sgpr 29
.amdhsa_next_free_vgpr 96
.amdhsa_kernarg_size 40
.kernarg_segment_size: 40
.sgpr_count: 31
"""
    return header+"".join(f".offset: {8*j}\n.value_kind: global_buffer\n" for j in range(5))*2


class TestClock(unittest.TestCase):
    def test_census(self):
        q=area([(1,5),(1,5),(5,9),(5,9)],1,2,2)
        self.assertEqual((q["integral_wave_ticks"],q["mean"],q["max_global"]),(16,2.,2))
        for bad in ([(1,2),(1,2)],[(1,2),(2,2)],[(-1,2),(2,3)]):
            with self.assertRaises(AssertionError):area(bad,1,1,2)

    def test_overlay(self):
        a,s=tag(text(),3,4)
        self.assertEqual(s["exits"],2)
        self.assertEqual(a.count("s_memrealtime"),3)
        self.assertEqual(a.count("global_store_dwordx4"),2)
        for before,after in (("global_buffer","by_value"),("free_sgpr 29","free_sgpr 91"),
                             ("private_segment_fixed_size 0","private_segment_fixed_size 4"),
                             ("user_sgpr_count 6","user_sgpr_count 4"),("offset: 8","offset: 16")):
            with self.assertRaises(AssertionError):tag(text().replace(before,after,1),3,4)
        with self.assertRaises(AssertionError):tag(text(),4,4)
        with self.assertRaises(AssertionError):tag(text(),3,1)


if __name__=="__main__":unittest.main()
