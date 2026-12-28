"""CPU regressions for the P800 handoff. These tests require no device or weights."""
from copy import deepcopy
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
from statistics import median
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "benchmarks/kunlun_p800"
with patch.object(sys, "path", [str(HERE), str(HERE / "evaluation"), *sys.path]):
    import check_attention as audit
    import holdout_prepare as prep
    import holdout_report as quality
    import holdout_runner as runner
    import scoring
    import stage as staging


@contextmanager
def directory(path):
    cwd = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(cwd)


def sample():
    return dict(audit=dict(natural_sampling=True, graph_replays=127,
                           scheduled_items=[8192] * 4 + [1] * 127 + [0],
                           portable_prefill_dispatch=dict(prefill_native_int8_qk=192)),
                projection_arm="candidate", bounded_routes=dict(calls=192), natural_token_ids=[2] * 128,
                long_mixed_launches={24576: 96, 32768: 96},
                long_history_sha256={24576: "new", 32768: "new"},
                long_history_binaries={24576: audit.STEM, 32768: audit.STEM},
                early_kv_launches={8192: 48, 16384: 48},
                direct_query_native_launches={8192: 48, 16384: 48})


class ReleaseTest(unittest.TestCase):
    def test_sample_and_graph(self):
        def fixed(row):
            audit.verify_sample(json.loads(json.dumps(row)), "new")

        fixed(sample())
        for key, value in (("long_mixed_launches", {24576: 96, 32768: 95}),
                           ("long_history_sha256", {24576: "new", 32768: "old"}),
                           ("long_history_binaries", {}), ("early_kv_launches", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                fixed(dict(sample(), **{key: value}))
        row = sample()
        row["audit"]["portable_prefill_dispatch"]["prefill_native_int8_qk"] = 191
        with self.assertRaises(ValueError):
            fixed(row)

    def test_release_keeps_the_measured_binaries_and_the_same_boundaries(self):
        dest = ROOT / "baselines/kunlun_p800/qwen3-30b-20261229"
        report, first, panel = [json.loads((dest / f"{name}.json").read_text(encoding="utf-8"))
                                for name in ("replay", "first-replay", "independent")]
        self.assertTrue(report["same_card"] and panel["same_device"])
        self.assertEqual(report["binaries"], first["binaries"])
        self.assertEqual(report["binaries"], panel["binaries"])
        self.assertNotEqual(report["binaries"]["binary"], audit.FROZEN)
        self.assertEqual(report["custom_loader_checks"], 48)
        self.assertEqual(report["long_calls_each"], {"24576": 96, "32768": 96})
        self.assertEqual(report["graph_replays_each"], 127)
        self.assertEqual(panel["graph_replays_each"], 127)
        for arm, data in report["fixed"].items():
            for key, values in data["samples_s"].items():
                self.assertEqual(len(values), 9)
                self.assertEqual(median(values), data["medians_s"][key])
                if arm != "portable":
                    other = report["fixed"]["portable"]["medians_s"][key]
                    self.assertAlmostEqual(median(values) / other, report["speedup"][arm][key])
        for values in report["attention"].values():
            for ctx, sample_data in values.items():
                if ctx != "aggregate":
                    self.assertLess(sample_data["l2"], 0.01)
                for field in ("device", "host"):
                    ms = sample_data[field]["ms"]
                    self.assertAlmostEqual(ms["fp16"] / ms["custom"], sample_data[field]["fp16_speedup"])

    def test_tail(self):
        n = 8192 * 32 * 128
        row = dict(context=32768, finite=True, passed=True, verified_full_writes=True,
                   independently_checked_guard=True, device_uuid="this-card", timing={"ms": 1},
                   output_elements=n, pytorch=dict(l2=0.0001, checked_values=n),
                   binary_sha256={"control": audit.FROZEN, audit.STEM: "new"})
        for key, value in (("device_uuid", "other-card"), ("verified_full_writes", False),
                           ("independently_checked_guard", False), ("binary_sha256", {}),
                           ("pytorch", dict(l2=.01, checked_values=n)),
                           ("pytorch", dict(l2=.001, checked_values=n - 1))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify_tail({"144": row, "191": dict(row, **{key: value})}, "new", "this-card")
        for uid in ("this-card", "another-idle-card"):
            updated = dict(row, device_uuid=uid)
            audit.verify_tail({"144": updated, "191": updated}, "new", uid)

    def test_prepare_only_stages_current_code(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp) / "new"
            staging.stage(root)
            with directory(root):
                staging.check_stage(root)
                self.assertFalse(Path("long_variant", audit.STEM + ".xpubin").exists())
                self.assertFalse(Path(audit.SHORT + ".xpubin").exists())
                hashes = audit.stage_hashes()
                target = Path("shared/backends/kunlun_p800/moe_scales.py")
                self.assertIn(target.as_posix(), hashes)
                target.write_text("# stale")
                with self.assertRaisesRegex(ValueError, "Stale"):
                    audit.stage_hashes()
                target.unlink()
                with self.assertRaisesRegex(ValueError, "Stale"):
                    audit.stage_hashes()
                Path("replay-source.json").write_text(json.dumps({"replay_schema": 3}))
                with self.assertRaises(ValueError):
                    staging.check_stage(root)

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "Bash launcher on Linux")
    def test_boundary_validates_snapshots_before_requesting_a_device(self):
        # An invalid fixture has to hit the checksum, even from another cwd.
        with tempfile.TemporaryDirectory() as tmp:
            for stem in ("c8192-l0", "c16384-l0", "c24576-l0", "c32768-l0", "c32768-l47"):
                (Path(tmp) / (stem + ".pt")).write_bytes(b"untrusted")
            result = subprocess.run(["bash", str(HERE / "tail.sh"), "boundary", "unused"],
                                    cwd=tmp, env={"PV_PAGES_DIR": tmp, "PATH": os.environ["PATH"], "LC_ALL": "C"},
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("c32768-l47.pt: FAILED", result.stdout)
            self.assertNotIn("unbound variable", result.stderr)

    def test_scopes_apply_only_to_private_export(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp) / "profile"
            staging.stage(root)
            with directory(root):
                runpy.run_path("apply_scope_profile.py")
                self.assertIn('trace_profile = True', Path("model_timeline.py").read_text(encoding="utf-8"))


class HoldoutTest(unittest.TestCase):
    def test_selection_excludes_question_variants_and_reused_sources(self):
        q = [(str(i), f"ask {i}", [str(i)], [f"p{i}"], "x") for i in range(16)]
        ranked = sorted(q, key=lambda x: prep.key("sample", "squad", x[0]))
        ranked[2] = (ranked[2][0], " " + ranked[0][1].upper(), ["x"], ["extra"], "x")
        ranked[3] = (*ranked[3][:3], ranked[1][3], "x")
        picks, excluded = prep.select({"squad": ranked}, per_shard={"squad": 1}, size=1)
        self.assertEqual(excluded["squad"], 2)
        self.assertEqual(picks["squad"], ranked[4:10])

    def test_natural_cannot_be_fixed(self):
        self.assertEqual(runner.validate(sample(), True, "new"), [2] * 128)
        for field, value in (("natural_sampling", False), ("graph_replays", 126), ("scheduled_items", [])):
            row = sample()
            row["audit"][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                runner.validate(row, True, "new")
        with self.assertRaises(AssertionError):
            runner.validate(dict(sample(), projection_arm="stock"), True, "new")

    def test_first_eos_exact_and_fields(self):
        class Tokenizer:
            eos_token_id = 9

            def token_to_id(self, _):
                return self.eos_token_id

            def decode(self, ids, **kwargs):
                return " ".join(str(i) for i in ids)

        tok = Tokenizer()
        self.assertTrue(scoring.benchmark_score(tok, [4, 9] + [5] * 126, ["The 4."])["correct"])
        self.assertFalse(scoring.benchmark_score(tok, [4, 5, 9] + [1] * 125, ["4"])["correct"])
        gold = [str(i) for i in range(100000, 100008)]
        ids = [int(x) for x in gold] + [100013, 9] + [1] * 118
        marks = scoring.grade(tok, ["lookup", None, gold, []], ids)
        self.assertEqual(marks["fields"], 1.)
        self.assertFalse(marks["correct"])

    def test_published_paired_scores(self):
        record = ROOT / "baselines/kunlun_p800/qwen3-30b-20261229/independent.json"
        report = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(report["manifest"], quality.PIN.read_text().strip())
        self.assertEqual(report["input_order_sha256"], quality.ORDER)
        names = {"H": "hotpot", "S": "squad", "L": "lookup"}
        tasks = [names[key] for key in report["domain_order"]]
        self.assertEqual(len(tasks), 384)
        rows = {}
        for arm in quality.ARMS:
            score = report["scores"][arm]
            flags = [int(bit) for bit in score["by_item"]]
            self.assertEqual(len(flags), len(tasks))
            self.assertEqual(sum(flags), score["exact"])
            rows[arm] = [dict(domain=d, score=dict(correct=c)) for d, c in zip(tasks, flags)]
            macro = []
            for task, n in prep.EACH.items():
                exact = sum(flag for d, flag in zip(tasks, flags) if d == task)
                self.assertEqual(tasks.count(task), n * 6)
                self.assertEqual(score["groups"][task]["exact"], exact)
                macro.append(exact / (n * 6))
            self.assertAlmostEqual(score["macro_em"], sum(macro) / 3)
        for arm in ("bf16", "w8a8"):
            paired = quality.paired(rows["portable"], rows[arm])
            stored = report["custom_minus"][arm]
            self.assertEqual(paired.keys(), stored.keys())
            for key, value in paired.items():
                if isinstance(value, list):
                    for left, right in zip(value, stored[key], strict=True):
                        self.assertAlmostEqual(left, right, places=12)
                else:
                    self.assertAlmostEqual(value, stored[key], places=12)

    def test_incomplete_and_cross_card_reports(self):
        rows = []
        for _ in range(6):
            for domain, count in prep.EACH.items():
                for _ in range(count):
                    rows.append(dict(domain=domain, input_hash=str(len(rows)), graph_replays=127,
                                     score=dict(correct=True, response_tokens=2, fields=1, token_f1=1)))
        data = dict(protocol=prep.PROTOCOL, manifest=quality.PIN.read_text().strip(),
                    sampler="natural-greedy-128-before-eos", graph="FULL_DECODE_ONLY",
                    device_uuid="A", completed=True, samples=rows, binaries=dict.fromkeys(
                        ["binary", "early", "sampler"], "a" * 64))
        reports = {k: dict(data, arm=k) for k in quality.ARMS}
        checked = patch.object(quality, "ORDER", quality.order_hash(rows))
        checked.start()
        self.addCleanup(checked.stop)
        quality.validate(reports["portable"], "portable")
        with self.assertRaises(ValueError):
            quality.validate(dict(reports["portable"], samples=rows[:-1]), "portable")
        bad = deepcopy(reports)
        bad["bf16"]["device_uuid"] = "B"
        with self.assertRaisesRegex(ValueError, "physical"):
            quality.compare(bad)
        bad = deepcopy(reports)
        bad["w8a8"]["samples"] = [rows[1], rows[0]] + rows[2:]
        with self.assertRaisesRegex(ValueError, "order"):
            quality.compare(bad)


if __name__ == "__main__":
    unittest.main()
