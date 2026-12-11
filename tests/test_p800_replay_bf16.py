import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/kunlun_p800/harness/verify_device_route_model.py"
EVIDENCE = ROOT / "baselines/kunlun_p800/qwen3-30b-20261211/evidence"
SPEC = importlib.util.spec_from_file_location("p800_summary", SCRIPT)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


class P800ReplayComparisonTest(unittest.TestCase):
    def setUp(self):
        self.custom = json.loads((EVIDENCE / "device-route-pairs.json").read_text(encoding="utf-8"))
        self.official = json.loads((EVIDENCE / "card7-bf16.json").read_text(encoding="utf-8"))
        self.custom["device_uuid"] = self.official["device_uuid"] = "GPU-test-card"
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bf16 = self.root / "bf16.json"

    def compare(self, official):
        self.bf16.write_text(json.dumps(official), encoding="utf-8")
        return SUMMARY.official_comparison(
            self.bf16, self.custom, {"prefill_s": 3.0, "decode_s": 1.0, "wall_s": 4.0},
        )

    def test_uses_medians_of_supplied_samples(self):
        self.official["median"] = dict(prefill_s=77, decode_s=77, wall_s=77)
        for index, row in enumerate(self.official["samples"]):
            row.update(prefill_s=4.0 + index, decode_s=1.0 + index, wall_s=5.0 + 2 * index)
        result = self.compare(self.official)
        self.assertEqual(result["official_bf16"]["medians_s"], dict(prefill_s=6.0, decode_s=3.0, wall_s=9.0))
        self.assertEqual(result["speedup"], dict(prefill_s=2.0, decode_s=3.0, wall_s=2.25))
        self.assertEqual(result["gap_to_1_5x_ms"], -2000.0)
        self.assertEqual(result["official_bf16"]["path"], str(self.bf16.resolve()))

    def test_rejects_unverified_or_mismatched_bf16(self):
        for field, value in (("device_uuid", None), ("device_uuid", "GPU-other-card"),
                             ("input_sha256", "different-prompt"), ("arm", "w8a8")):
            with self.subTest(field=field, value=value):
                wrong = {**self.official, field: value}
                with self.assertRaises(ValueError):
                    self.compare(wrong)

        wrong_graph = copy.deepcopy(self.official)
        wrong_graph["options"]["compilation_config"]["cudagraph_capture_sizes"] = [2]
        with self.assertRaisesRegex(ValueError, "compilation_config"):
            self.compare(wrong_graph)

        wrong_replays = copy.deepcopy(self.official)
        wrong_replays["samples"][0]["audit"]["graph_replays"] = 0
        with self.assertRaisesRegex(ValueError, "graph replay count"):
            self.compare(wrong_replays)

    def test_without_bf16_file_writes_only_custom_comparison(self):
        self.custom["samples"] = self.custom["samples"][:2]
        (self.root / "results").mkdir()
        (self.root / "results" / f"{SUMMARY.TAG}.json").write_text(json.dumps(self.custom), encoding="utf-8")
        (self.root / f"{SUMMARY.TAG}.status").write_text("0\n", encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPT), "--repeats", "1"], cwd=self.root, check=True, capture_output=True)
        summary = json.loads((self.root / "device-route-verified-summary.json").read_text(encoding="utf-8"))
        self.assertIn("medians_s", summary)
        self.assertNotIn("speedup", summary)
        self.assertNotIn("gap_to_1_5x_ms", summary)


if __name__ == "__main__":
    unittest.main()
