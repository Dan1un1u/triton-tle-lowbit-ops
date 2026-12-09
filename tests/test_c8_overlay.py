import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
BACKEND = Path("src/lowbit_ops/backends/ascend_910c")
PIPELINE = ROOT / BACKEND / "c8_pipeline"


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class C8OverlayTest(unittest.TestCase):
    def test_clean_checkout_assembles_pinned_worker(self):
        pins = json.loads((PIPELINE / "evidence/overlay-sha256.json").read_text())
        self.assertEqual(len(pins), 64)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "worker"
            subprocess.run([sys.executable, str(PIPELINE / "prepare_overlay.py"), str(output)],
                           cwd=directory, check=True, capture_output=True)
            actual = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in output.iterdir()}
        self.assertEqual(actual, pins)

    def test_candidate_stages_current_sources_and_records_built_objects(self):
        replay = load_script(ROOT / "benchmarks/replay.py")
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            project = scratch / "checkout"
            shutil.copytree(ROOT / BACKEND / "c8_pipeline", project / BACKEND / "c8_pipeline")
            shutil.copytree(ROOT / BACKEND / "c8-decode-host-compat-v2",
                            project / BACKEND / "c8-decode-host-compat-v2")
            source = project / BACKEND / "c8_pipeline/overlay/c8_pipeline_runtime.py"
            edit = source.read_bytes() + b"\n# candidate implementation\n"
            source.write_bytes(edit)
            dest = scratch / "candidate"
            with (patch.object(replay, "ROOT", project),
                  patch.object(replay, "git", side_effect=["current-source-commit", " M " + source.name]),
                  patch.object(replay.subprocess, "run") as launcher):
                replay.main(["ascend_910c", "--candidate", "--dest", str(dest), "--", "e2e"])

            script = dest / "c8_pipeline/replay.sh"
            launcher.assert_called_once_with(["bash", str(script), "e2e", "--candidate"],
                                             cwd=dest, check=True)
            self.assertEqual(json.loads((dest / "candidate.json").read_text())["source_commit"],
                             "current-source-commit")
            self.assertEqual(list((dest / "c8_pipeline/kernels").glob("*.o")), [])

            objects = scratch / "compiled"
            objects.mkdir()
            prepare = load_script(dest / "c8_pipeline/prepare_overlay.py")
            for name in prepare.C8_OBJECTS:
                (objects / name).write_bytes(f"candidate build of {name}".encode())
            overlay = scratch / "worker"
            prepare.stage_overlay(overlay, candidate_kernels=objects)
            worker_source = edit.replace(b"\r\n", b"\n")
            self.assertEqual((overlay / source.name).read_bytes(), worker_source)
            manifest = json.loads((overlay / prepare.CANDIDATE_MANIFEST).read_text())
            self.assertEqual(manifest["worker_files"][source.name], hashlib.sha256(worker_source).hexdigest())
            self.assertEqual(manifest["native_objects"], {
                name: hashlib.sha256((objects / name).read_bytes()).hexdigest()
                for name in prepare.C8_OBJECTS
            })

    def test_candidate_summary_requires_matching_artifacts_on_both_ranks(self):
        summarize = load_script(PIPELINE / "summarize.py").summarize
        report = json.loads((PIPELINE / "evidence/e2e.json").read_text())
        files = ("gate_half_vllm_overlay.py", "c8_fixpipe_runtime.py", "c8_pipeline_runtime.py",
                 "swiglu_quant_native_runtime.py")
        manifest = {"native_objects": {"c8_fixpipe_band.o": "candidate-object-digest"},
                    "worker_files": {name: "candidate-worker-digest" for name in files}}
        for pair in report["warmups"] + report["samples"]:
            for arm in pair["order"]:
                for worker in pair[arm]["gate_half_workers"]:
                    worker["candidate_artifacts"] = manifest
        self.assertEqual(summarize(report, manifest)["candidate_artifacts"], manifest)
        mismatched = report["samples"][-1]["pipe8"]["gate_half_workers"][1]
        mismatched["candidate_artifacts"] = {"native_objects": {"c8_fixpipe_band.o": "frozen"}}
        with self.assertRaisesRegex(ValueError, "did not report the staged C8 candidate"):
            summarize(report, manifest)
