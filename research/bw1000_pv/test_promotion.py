"""Run with python3 -B test_promotion.py. No accelerator or private cases required."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import promotion
import qualification

ARCHIVE = Path(__file__).resolve().parent / "next_evidence"


class PromotionTest(unittest.TestCase):
    def test_corpus_id_maps_to_the_sealed_squad_request(self):
        meta = {"squad_alternate": [], "identities": {}, "inputs": {}}
        for i in range(12):
            raw_id = f"case{i}"
            # Same encoding as the frozen prepare_short_qa.key helper.
            row_id = sha256(f'["pv-short32-v1","row","squad","{raw_id}"]'.encode()).hexdigest()
            request = sha256(f"request{i}".encode()).hexdigest()
            meta["squad_alternate"].append(raw_id)
            meta["identities"][row_id] = [request, "group"]
            meta["inputs"][request] = "squad"
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"panel.json"
            path.write_bytes(json.dumps(meta).encode())
            with patch.object(qualification, "SEAL2", promotion.sha(path)):
                result = qualification.alternate_receipt(path)
                self.assertEqual(result["excluded"], sorted(meta["inputs"]))
                path.write_bytes(path.read_bytes()+b" ")
                with self.assertRaises(AssertionError):
                    qualification.alternate_receipt(path)
            meta["inputs"][request] = "hotpot"
            path.write_bytes(json.dumps(meta).encode())
            with patch.object(qualification, "SEAL2", promotion.sha(path)):
                with self.assertRaises(AssertionError):
                    qualification.alternate_receipt(path)

    def test_locked_graph_excludes_direct_o(self):
        for path, key in [("s241holdoutsuite/candidate", "s241"), ("s296suite/candidate", "s296")]:
            cfg = promotion.read(ARCHIVE/(path+".json"))["config"]
            promotion.recipe(cfg, key)
            cfg["refinement"]["sha256"] = "a"*64
            with self.assertRaises(AssertionError):
                promotion.recipe(cfg, key)
        other = promotion.read(ARCHIVE/"s296suite/bridge_natural.json")["config"]
        with self.assertRaises(AssertionError):
            promotion.recipe(other, "s296")

    def test_l2_and_missing_tail_are_detected(self):
        op = promotion.read(ARCHIVE/"s241/both.json")
        tests = promotion.read(ARCHIVE/"s241live/checked.json")["tests"]
        self.assertTrue(promotion.numerical_ok(promotion.metrics(op, tests)))
        tests[0]["head_same_l2"][0] = .01
        self.assertFalse(promotion.numerical_ok(promotion.metrics(op, tests)))
        with self.assertRaises(AssertionError):
            promotion.metrics(op, tests[:-1])

    def test_faster_alone_is_insufficient(self):
        pre = {"ms":{"full":{"speed":2.4}}, "op_same":.0001,
               "error":{k:{"maximum":.009} for k in
                        ("same_l2", "head_same_l2", "pv_only_l2", "head_pv_l2")}}
        def compare(n):
            return {"tasks":{"all":{"delta":-n/384, "ci95":[-.04,.01]}},
                    "speed":{"wall_s":{"saved_ci95_ms":[48.,55.]}}}
        pairs = {"s296_vs_native":compare(11), "s296_vs_s241":compare(3),
                 "s296_vs_bf16":{"speed":{"wall_s":{"ratio":2.025}}}}
        summary = {"n":384,"draws":20000,"seed":261226,"pairs":pairs}
        parts = {"each":[{"shard":i,"saved_ms":51.} for i in range(6)]}

        def pick():
            return promotion.decision(pre, summary, parts)["selected"]

        self.assertEqual(pick(),"S296")
        pairs["s296_vs_s241"] = compare(4)
        self.assertEqual(pick(),"S241")
        pairs["s296_vs_s241"] = compare(0)
        pairs["s296_vs_native"] = compare(12)
        self.assertEqual(pick(),"S241")
        pairs["s296_vs_native"] = compare(1)
        pairs["s296_vs_native"]["tasks"]["all"]["ci95"][-1] = -.0001
        self.assertEqual(pick(),"S241")
        pairs["s296_vs_native"] = compare(0)
        parts["each"][5]["saved_ms"] = 0.
        self.assertEqual(pick(),"S241")
        parts["each"][5]["saved_ms"] = 50.
        pairs["s296_vs_s241"]["speed"]["wall_s"]["saved_ci95_ms"][0] = 0.
        self.assertEqual(pick(),"S241")


if __name__ == "__main__":
    unittest.main()
