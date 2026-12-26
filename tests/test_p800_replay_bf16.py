import copy
from hashlib import sha256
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
def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SUMMARY = load_script(SCRIPT)
REPLAY_DIR = SCRIPT.parents[1]
STAGE = load_script(REPLAY_DIR / "stage.py")
ENVIRONMENT = load_script(REPLAY_DIR / "verify_environment.py")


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

    def test_each_comparison_can_use_a_different_card(self):
        for uuid in ("GPU-first-idle-card", "GPU-second-idle-card"):
            with self.subTest(uuid=uuid):
                self.custom["device_uuid"] = self.official["device_uuid"] = uuid
                self.assertEqual(self.compare(self.official)["official_bf16"]["device_uuid"], uuid)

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

    def test_historical_fixture_cannot_prove_physical_layouts(self):
        self.custom.pop("layout_proof", None)
        with self.assertRaises(KeyError):
            SUMMARY.summarize(self.custom, 9)

    @staticmethod
    def mock_layouts():
        # Synthetic unit-test inputs only. Keep the immutable original
        # handoff JSON unchanged and require fresh layouts in real runs.
        rows = {"stock": [], "candidate": []}
        for i in range(4):
            key = sha256(f"test-order-{i}".encode()).hexdigest()
            common = dict(slot=i, pages=257, page_order_sha256=key)
            rows["stock"].append(dict(**common, logits=dict(
                rows=128, full_logits_sha256=sha256(f"test-logits-{i}".encode()).hexdigest())))
            rows["candidate"].append(dict(**common, routes=dict(calls=192, checks=192),
                logits=dict(rows=128, max_relative_l2=0, different_logit_rows=0, different_argmax_rows=[])))
        return rows

    def test_rejects_mismatched_physical_layout(self):
        self.custom["layout_proof"] = self.mock_layouts()
        self.custom["layout_proof"]["candidate"][2]["page_order_sha256"] = "f" * 64
        with self.assertRaises(AssertionError):
            SUMMARY.summarize(self.custom, 9)

    def test_without_bf16_file_writes_only_custom_comparison(self):
        self.custom["samples"] = self.custom["samples"][:2]
        self.custom["layout_proof"] = self.mock_layouts()
        (self.root / "results").mkdir()
        (self.root / "results" / f"{SUMMARY.TAG}.json").write_text(json.dumps(self.custom), encoding="utf-8")
        (self.root / f"{SUMMARY.TAG}.status").write_text("0\n", encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPT), "--repeats", "1"], cwd=self.root, check=True, capture_output=True)
        summary = json.loads((self.root / "device-route-verified-summary.json").read_text(encoding="utf-8"))
        self.assertIn("medians_s", summary)
        self.assertNotIn("speedup", summary)
        self.assertNotIn("gap_to_1_5x_ms", summary)


class P800ReplayInputsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_rejects_a_run_staged_before_the_uuid_contract(self):
        marker = self.root / "replay-source.json"
        marker.write_text(json.dumps({"commit": "older"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incompatible replay layout"):
            STAGE.check_stage(self.root)
        marker.write_text(json.dumps({"replay_schema": STAGE.REPLAY_SCHEMA}), encoding="utf-8")
        STAGE.check_stage(self.root)

    def test_checks_the_pins_for_inputs_used_by_each_mode(self):
        digest = sha256(b"locked").hexdigest()
        environment = dict(container_image="sha256:measured", shared_assets_manifest="environment.sha256",
                           model_config_sha256={"bf16": digest, "w8a8": digest})
        (self.root / "baseline.json").write_text(json.dumps({"environment": environment}), encoding="utf-8")
        (self.root / "environment.sha256").write_text(
            f"{digest}  flagtree/compiler\n{digest}  tail-fixtures/tail.pt\n", encoding="utf-8",
        )
        flagtree, fixtures = self.root / "flagtree", self.root / "fixtures"
        flagtree.mkdir()
        fixtures.mkdir()
        (flagtree / "compiler").write_bytes(b"locked")
        tail = fixtures / "tail.pt"
        tail.write_bytes(b"changed")
        config = self.root / "config.json"
        config.write_bytes(b"locked")
        ENVIRONMENT.verify_environment(self.root, "sha256:measured", flagtree, model_config=config, precision="bf16")
        with self.assertRaisesRegex(ValueError, "tail.pt"):
            ENVIRONMENT.verify_environment(self.root, "sha256:measured", flagtree, tail_fixtures=fixtures)
        tail.write_bytes(b"locked")
        ENVIRONMENT.verify_environment(self.root, "sha256:measured", flagtree, tail_fixtures=fixtures)
        config.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "config.json"):
            ENVIRONMENT.verify_environment(self.root, "sha256:measured", flagtree, model_config=config, precision="bf16")
        with self.assertRaisesRegex(ValueError, "differs from the P800 replay image"):
            ENVIRONMENT.verify_environment(self.root, "sha256:other", flagtree)


if __name__ == "__main__":
    unittest.main()
