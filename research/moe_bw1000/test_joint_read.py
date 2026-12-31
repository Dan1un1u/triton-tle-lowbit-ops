import unittest
from ffn_joint_read import waits,VM,edit,ORDER,WEIGHT,RIGHT,GAMMA,RESIDUAL,SKIP,MODES


def skeleton():
    body=["s_lshl_b32 s4, s6, 5",ORDER,ORDER.replace("[1:4]","[5:8]")+" offset:16",
          "s_waitcnt vmcnt(1)","s_waitcnt vmcnt(0)"]
    for i in (1,5,2,6,3,4,7,8):
        body.extend((f"v_lshl_or_b32 v1, v{i}, 12, v9",
                     "buffer_load_dwordx4 v[1:4], v1, s[8:11], 0 offen"))
        if i==7:body.append(WEIGHT)
    body.extend(("s_waitcnt vmcnt(8)",RIGHT))
    body.extend(f"s_waitcnt vmcnt({a})" for a in VM[3:9])
    body.extend((RESIDUAL,"s_waitcnt vmcnt(1)","s_waitcnt vmcnt(0)",
                 SKIP,"s_barrier",GAMMA,"v_mov_b32_e32 v9, 0","s_waitcnt vmcnt(0)",
                 "s_endpgm",".amdhsa_next_free_sgpr 24",".sgpr_count: 26",
                 ".amdhsa_next_free_vgpr 76",".vgpr_count: 76"))
    return "".join("\t"+line+"\n" for line in body)


class TestJoint(unittest.TestCase):
    def test_waits(self):
        self.assertEqual(waits(False,False),list(VM))
        self.assertEqual(waits(True,False),[1,0,7,5,3,2,1,1,0,1,0,0])
        self.assertEqual(waits(True,True)[9:],[2,1,0])
        # Entries already required by the original wait are still retired.
        for gamma in (False,True):
            for i,n in enumerate((9,10,10,10,10,10,10,11,11),2):
                retired=sum(x not in (8,10) for x in range(1,n-VM[i]+1))
                count=sum(x not in (8,10) for x in range(1,n+1))
                self.assertEqual(count+int(gamma and n==11)-waits(True,gamma)[i],retired)
    def test_variants(self):
        t=skeleton()
        self.assertEqual(len(set(edit(t,k) for k in MODES)),len(MODES))
        self.assertEqual(edit(t,"down_s").count(" slc"),8)
        for name in ("uniform","uniform_gamma"):
            obj=edit(t,name)
            self.assertEqual(obj.count("s_load_dwordx8"),2)
            self.assertNotIn("v42, s[0:3]",obj)
            for i in range(24,32):
                self.assertIn(f", s{i}, 12, v9",obj)
        for old in (ORDER,RIGHT,SKIP,GAMMA,".sgpr_count: 26","s_waitcnt vmcnt(8)"):
            with self.assertRaises(AssertionError):edit(t.replace(old,"",1),"uniform_gamma")


if __name__=="__main__":unittest.main()
