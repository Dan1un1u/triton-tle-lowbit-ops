"""Regression checks for mixing up the standalone kernel, frozen S8 and a candidate."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/ascend_910c/attention.py"
SPEC = importlib.util.spec_from_file_location("c8_attention_replay", SCRIPT)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class AttentionHandoffTest(unittest.TestCase):
    def test_use_pipe8_column_from_frozen_summary(self):
        summary = replay.read(replay.PIPELINE / "evidence/e2e-summary.json")
        timings = replay.pipe8_times(summary)
        self.assertEqual(set(timings), {"Prefill", "Decode", "整请求"})
        self.assertEqual(timings["Prefill"], summary["phases"][0]["pipe8_p50_ms"])

    def test_build_binds_both_source_and_object(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            source = work / "source"
            (source / "kernels").mkdir(parents=True)
            (source / "build.sh").write_text("build")
            mlir = source / "kernels/shared-s8.mlir"
            mlir.write_text("first")
            (work / "objects").mkdir()
            binary = work / "objects/shared-s8.o"
            binary.write_bytes(b"test")
            sha = replay.digest(binary)
            replay.save(work / "build.json", dict(source=replay.source_ids(source), image=replay.IMAGE_ID, sha256=sha))
            with patch.object(replay, "SOURCE", source):
                self.assertEqual(replay.check_build(work), sha)
                mlir.write_text("second")
                with self.assertRaisesRegex(ValueError, "Source changed"):
                    replay.check_build(work)
                mlir.write_text("first")
                binary.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "Candidate differs"):
                    replay.check_build(work)

    def test_operator_rejects_missing_fallback_and_bad_graph(self):
        def proof():
            return dict(finite=True, complete=0.0001, flags_equal=True, rejected=1, reference_rejected=1)

        def row():
            return {
                "checks": {name: {"candidate": proof()} for name in ("normal", "forced_fallback")},
                "graph_checks": {edge + "_candidate": proof() for edge in ("ready", "complete")},
            }

        report = dict(completed=True, query_tokens=8192, rounds=24,
                      binary_sha256={"s8": replay.BASELINE, "candidate": "new"},
                      ranks={rank: {"32768": row(), "24576": row()} for rank in ("0", "1")})
        replay.check_operator(report, "new")
        tail = report["ranks"]["1"]["32768"]
        tail["checks"]["forced_fallback"]["candidate"].update(rejected=0, reference_rejected=0)
        with self.assertRaises(ValueError):
            replay.check_operator(report, "new")
        tail["checks"]["forced_fallback"]["candidate"] = proof()
        tail["graph_checks"]["complete_candidate"]["complete"] = .01
        with self.assertRaises(ValueError):
            replay.check_operator(report, "new")

    def test_model_checks_every_rank_context_and_call_count(self):
        def worker(rank):
            return dict(rank=rank, context_calls={"16384": 48, "24576": 48, "32768": 48},
                        context_binaries={"16384": replay.F16, "24576": "new", "32768": "new"})

        def pair():
            return {arm: {"attention_dispatch": [worker(0), worker(1)]} for arm in ("pipe8", "serial")}

        checks = [{"context": size, "same_precision_l2": .0001} for size in (16384, 24576, 32768)] * 3
        report = dict(completed=True, physical_board=4, physical_devices=[8, 9], shared_reference=[checks, checks],
                      warmups=[pair(), pair()], samples=[pair() for _ in range(12)])
        self.assertEqual(replay.check_model(report, 4, "new"), .0001)
        rank1 = report["samples"][-1]["pipe8"]["attention_dispatch"][1]
        rank1["context_binaries"]["32768"] = replay.BASELINE
        with self.assertRaisesRegex(ValueError, "dispatch"):
            replay.check_model(report, 4, "new")
        rank1["context_binaries"]["32768"] = "new"
        rank1["context_calls"]["24576"] = 47
        with self.assertRaisesRegex(ValueError, "dispatch"):
            replay.check_model(report, 4, "new")
