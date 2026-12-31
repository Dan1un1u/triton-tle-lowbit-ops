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
