"""CPU tests using symbolic panels. Actual ISA input also has to match by hash."""
import unittest
from ffn_hcu_window import transform,SHIFTS,static_mmac,DOT,registers


def mock():
    seq=[]
    for i in range(3):
        seq.extend(["s_waitcnt lgkmcnt(0)","s_barrier"])
        for j in range(8):
            u=64+4*j
            seq.append(f"ds_read2st64_b64 v[{u}:{u+3}], v48 offset0:{i}")
        seq.append("s_waitcnt lgkmcnt(0)")
        for j in range(32):
            u=64+4*(j//4)
            seq.append(f"{DOT}v[0:3], v[{u}:{u+1}], v[{u+2}:{u+3}], v[0:3]")
        seq.append("ds_write_b64 v17, v[55:56]")
    return seq


class NewWindow(unittest.TestCase):
    def test_all_schedules(self):
        a=mock()
        for key,(count,reads,_,mode) in SHIFTS.items():
            b=transform(a,96,108,3,key)
            self.assertEqual(len(b),len(a))
            self.assertEqual(sum(t.startswith(DOT) for t in b),96)
            self.assertEqual(108 in registers("\n".join(b)),mode==2)
            at=b.index("ds_write_b64 v17, v[55:56]")
            self.assertEqual(sum(t.startswith(DOT) for t in b[:at]),32-count)
            self.assertEqual(static_mmac("gate",key),1072)
            self.assertEqual(static_mmac("down",key),432)

    def test_stale_operands(self):
        a=mock()
        a[a.index("ds_write_b64 v17, v[55:56]")]="ds_write_b64 v17, v[95:96]"
        with self.assertRaises(AssertionError):
            transform(a,96,108,3,"far8")

    def test_misplaced_low_phase(self):
        a=mock()
        a[2]=a[6]
        with self.assertRaises(AssertionError):
            transform(a,96,108,3,"short8")

    def test_label_overlap(self):
        a=mock()
        a[-1]="ds_write_b64 v17, v[108:109]"
        with self.assertRaises(AssertionError):
            transform(a,96,108,3,"spread8")

    def test_address_dependency(self):
        a=mock()
        a.insert(44,"v_add_u32_e32 v0, v2, v3")
        with self.assertRaises(AssertionError):
            transform(a,96,108,3,"far16")


if __name__=="__main__":
    unittest.main()
