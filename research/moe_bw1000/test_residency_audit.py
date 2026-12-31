import json
from pathlib import Path
import unittest

from residency_audit import compare, validate


EV = Path(__file__).with_name("evidence")


class RelatedEvidence(unittest.TestCase):
    def setUp(self):
        def read(label):
            return json.loads((EV / (label + "-op.json")).read_bytes())
        self.clock = read("m247d")
        self.op = read("m260op")
        self.probe = read("m263")

    def test_third_chunk(self):
        data = compare(EV, (120,))[120]
        for op in ("down", "gate"):
            row = data[op]
            self.assertLess(row["delta_pct"], -15)
            self.assertTrue(all(t > 0 for t in row["order_delta"]["SQ_WAIT_INST_LDS"]))
            self.assertEqual(row["per_wave_delta"]["SQ_LDS_BANK_CONFLICT"],0)
            self.assertEqual(row["per_wave_delta"]["SQ_INSTS_VALU"],0)
        self.assertGreater(min(data["gate"]["order_delta"]["FetchSize"]),20)
        self.assertEqual(data["encode"]["read_MiB"][0],data["encode"]["read_MiB"][1])

    def test_all_three_real_sites_and_both_counter_orders(self):
        evidence = compare(EV)
        self.assertEqual(tuple(evidence),(0,60,120))
        for site, group in evidence.items():
            with self.subTest(site=site):
                self.assertEqual(set(group),{"gate","down","joint","post","encode"})
                for key, sample in group.items():
                    # Do not assume a lower wait count implies a shorter kernel.
                    self.assertLess(sample["delta_pct"],0)
                    for name,number in sample["per_wave_delta"].items():
                        if name != "SQ_WAIT_INST_LDS":
                            self.assertEqual(number,0, (site,key,name))
                for key in ("gate","down"):
                    sample=group[key]
                    self.assertEqual((sample["control_lds"],sample["selected_lds"]),(36864,32768))
                    for metric in ("FetchSize","SQ_WAIT_INST_LDS"):
                        self.assertGreater(min(sample["order_delta"][metric]),0)
                    self.assertLess(max(sample["order_delta"]["GRBM_GUI_ACTIVE"]),0)
                self.assertGreater(min(group["gate"]["order_delta"]["FetchSize"]),18)
                read_change_bytes = [x*2**20 for x in group["encode"]["order_delta"]["FetchSize"]]
                self.assertEqual(read_change_bytes,[0,64] if site==60 else [0,0])
                self.assertEqual(group["encode"]["order_delta"]["WriteSize"],[0,0])
                self.assertLess(group["encode"]["delta_pct"],-4)

    def test_duplicate_site_not_independent(self):
        with self.assertRaises(AssertionError):
            compare(EV,(60,60))

    def test_candidate_drift(self):
        self.op["norm"]["rowparity"]["sha256"]="f"*64
        with self.assertRaises(AssertionError):
            validate(self.probe,self.clock,self.op,120)

    def test_order_or_scale_drift(self):
        seq = self.probe["calls"]["gate"]["32768"]["passes"]["FetchSize"]["samples"]
        seq.reverse()
        with self.assertRaises(AssertionError):
            validate(self.probe,self.clock,self.op,120)

    def test_times_must_come_from_uninstrumented_image(self):
        obs = self.clock["observations"]["down"]["36864"]
        obs["stock_us"] = obs["probe_us"]
        with self.assertRaises(AssertionError):
            validate(self.probe,self.clock,self.op,120)

    def test_layer_mixup(self):
        self.probe["site"] = 0
        with self.assertRaises(AssertionError):
            validate(self.probe,self.clock,self.op,0)


if __name__ == "__main__":
    unittest.main()
