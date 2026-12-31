"""Check the M260 adapter against the exact release and its public op record on CPU."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
STUDY = "research/moe_bw1000"
TRACK = json.loads((ROOT / "recipes/qwen3_30b_a3b/pipelines/hygon_bw1000.json").read_bytes())["moe"]
RUNTIME = TRACK["workspace"]["runtime"]
BACKEND = ROOT / "src/lowbit_ops/backends/hygon_bw1000/m260"


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for commit in (TRACK["commit"], RUNTIME):
            if subprocess.call(["git", "cat-file", "-e", commit + "^{commit}"],
                               cwd=ROOT, stderr=subprocess.DEVNULL):
                raise unittest.SkipTest("fetch research/moe-bw1000 for M260 replay")
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        archive = Path(temp.name) / "pinned.zip"
        subprocess.check_call(["git", "archive", "--format=zip", "-o", str(archive),
                               RUNTIME, "--", STUDY + "/ffn_*.py"], cwd=ROOT)
        cls.record = json.loads(subprocess.check_output([
            "git", "show", TRACK["commit"] + ":" + STUDY + "/evidence/m260op-op.json"], cwd=ROOT))
        before = set(sys.modules)
        sys.path[:0] = [str(BACKEND), str(archive / STUDY)]

        def restore():
            del sys.path[:2]
            for name in set(sys.modules) - before:
                if name.startswith("ffn_"):
                    del sys.modules[name]

        cls.addClassCleanup(restore)
        cls.gate = importlib.import_module("ffn_issue_live")
        cls.down = importlib.import_module("ffn_duet_live")
        cls.dev = importlib.import_module("ffn_dev_policy")

    def test_measured_write_s_and_unknown_image(self):
        for role, adapter in (("gate", self.gate), ("down", self.down)):
            proof = self.record[role + "_issue"]
            adapter.validate(proof, self.record["binaries"])
            self.assertIn("write_g", adapter.OPTIONS_BY_KEY)
            self.assertNotIn("write_s", self.dev.POLICIES)
            self.dev.check_image({}, role, "write_s", proof["code"], proof["code"])
            with self.assertRaisesRegex(ValueError, "frozen"):
                self.dev.check_image({}, role, "write_s", proof["code"], "0" * 64)

    def test_only_the_selected_sites_can_change(self):
        for role, adapter in (("gate", self.gate), ("down", self.down)):
            proof = deepcopy(self.record[role + "_issue"])
            if role == "gate":
                proof["schedule"]["gate_recipe"] = "write_g"
            else:
                proof["key"] = "write_g"
            proof["schedule"]["cache_policy"] = "glc"
            adapter.validate(proof, self.record["binaries"])
            for field, bad in (("sites", 0), ("cache_policy", "slc"), ("control_asm", "0" * 64)):
                wrong = dict(proof, schedule=dict(proof["schedule"], **{field: bad}))
                with self.assertRaises(ValueError):
                    adapter.validate(wrong, self.record["binaries"])

    def test_candidate_needs_four_real_sites_and_its_own_image(self):
        tests = [dict(row, site=int(k)) for k, row in self.record["site_checks"].items()]
        source = "a" * 40
        for role, arm in (("gate", "p_issue"), ("down", "p_duet")):
            plan = {"task": "lab", "study": {"source": source}}
            code = "c" * 64
            binding = self.dev.check_image(plan, role, "write_g", None, code)
            key = role + "_issue"
            proof = dict(binding, key="write_g", schedule={"gate_recipe": "write_g"},
                         code=code, input_code="f" * 64)
            report = dict(verified=True, study=source, tests=tests, **{key: proof})
            self.dev.verify_report(report)
            for invalid in (dict(verified=False), dict(tests=tests[:3]), dict(study="b" * 40)):
                with self.assertRaises(ValueError):
                    self.dev.verify_report(dict(report, **invalid))
            wrong = deepcopy(report)
            wrong["tests"][0]["checks"][arm]["output_l2"] = .01
            with self.assertRaisesRegex(ValueError, "L2"):
                self.dev.verify_report(wrong)
            plan.update(task="natural", **{key: proof})
            self.dev.check_image(plan, role, "write_g", None, code)
            with self.assertRaises(ValueError):
                self.dev.check_image(plan, role, "write_g", None, "e" * 64)
            with self.assertRaises(ValueError):
                self.dev.check_image(dict(plan, study={"source": "f" * 40}),
                                     role, "write_g", None, code)


if __name__ == "__main__":
    unittest.main()
