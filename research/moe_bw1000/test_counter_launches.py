"""A dynamic LDS mismatch is invisible in an otherwise valid binary receipt."""
import unittest

from ffn_budget import expected
from flow import projection_launches


class CounterLaunchTests(unittest.TestCase):
    def setUp(self):
        budget=expected("norm4-code3")
        self.proof=dict(study="revision",fixture="capture",site_checks={"191":{}},
                        binaries={"s296":{},"p_duet":{}},wave_budget=budget,
                        gate_issue={"lds":32768},down_issue={"lds":32768})
        self.counters=dict(study="revision",index="capture",case=191,kernels={})
        for name,grid,threads,lds,blocks in [
                ("gate",7668,256,16384,4),("encode",4096,256,64,5),("down",10224,512,32768,2),
                ("gate_p_duet",3834,512,32768,2),("encode_p_duet",4096,256,20480,3),
                ("down_p_duet",5112,512,32768,2)]:
            stage,_,arm=name.partition("_")
            image=budget["roles"]["encode"]["program"] if name=="encode_p_duet" else {"sha256":name}
            self.proof["binaries"][arm or "s296"][stage]=image
            cap=dict(groups=grid,threads=threads,lds=lds,blocks_per_cu=blocks,
                     program=image["sha256"],waves_per_cu=threads//64*blocks,grid_waves=grid*threads//64)
            self.counters["kernels"][name]=dict(sha256=image["sha256"],ceiling=cap,waves=cap["grid_waves"])

    def test_dynamic_request(self):
        values=projection_launches(self.proof,self.counters)
        self.assertEqual(values["encode_p_duet"],(20480,12))
        self.assertEqual(values["encode"],(64,20))

    def test_matching_bytes_incorrect_capacity(self):
        limits=self.counters["kernels"]["encode_p_duet"]["ceiling"]
        limits.update(lds=64,blocks_per_cu=5,waves_per_cu=20)
        with self.assertRaises(AssertionError):
            projection_launches(self.proof,self.counters)

    def test_wrong_site_or_program_or_launch(self):
        for item,key,value in [(self.counters,"case",190),
                (self.counters["kernels"]["gate_p_duet"],"sha256","gate"),
                (self.counters["kernels"]["down"]["ceiling"],"groups",5112)]:
            saved=item[key]
            item[key]=value
            with self.assertRaises(AssertionError):
                projection_launches(self.proof,self.counters)
            item[key]=saved

    def test_unlimited_encoder(self):
        self.proof.pop("wave_budget")
        limits=self.counters["kernels"]["encode_p_duet"]["ceiling"]
        limits.update(lds=64,blocks_per_cu=5,waves_per_cu=20)
        self.assertEqual(projection_launches(self.proof,self.counters)["encode_p_duet"],(64,20))
