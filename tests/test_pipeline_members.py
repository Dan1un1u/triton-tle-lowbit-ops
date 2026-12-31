"""Check candidate routing without hardware."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import member_run as member
import pipeline_workspace as ws

spec = importlib.util.spec_from_file_location(
    "orbit_overlay", ROOT / "research/ascend_910c/c8_orbit/zw_schedule.py")
orbit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orbit)


class MemberTests(unittest.TestCase):
    def test_orbit_pack_and_device_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "candidate", Path(td) / "build"
            src.mkdir()
            dst.mkdir()
            for name in orbit.FILES:
                (src / name).write_bytes(b"new")
                (dst / name).write_bytes(b"baseline")
            header = src / "my_tile.hpp"
            header.write_bytes(b"#define TILE 2")
            self.assertIn(header.name, orbit.candidate_files(src))
            with patch.object(orbit, "__file__", str(src.parent / "zw_schedule.py")):
                orbit.copy_candidate(dst)
                self.assertEqual((dst / header.name).read_bytes(), header.read_bytes())
                self.assertEqual((dst / orbit.FILES[0]).read_bytes(), b"new")
                with self.assertRaises(FileExistsError):
                    orbit.copy_candidate(dst)
            header.rename(src / "unregistered.py")
            with self.assertRaises(ValueError):
                orbit.candidate_files(src)
            (src / "unregistered.py").unlink()
            (src / orbit.FILES[0]).unlink()
            with self.assertRaises(FileNotFoundError):
                orbit.candidate_files(src)

    def test_runner_selects_recipe_from_receipt(self):
        job = dict(chip="ascend_910c", track="moe", launcher="owner_kit.py", mode="baseline")
        args = ["pack", "/out/m.tgz"]
        self.assertNotIn("--candidate", member.command(job, args))
        job["mode"] = "candidate"
        self.assertIn("--candidate", member.command(job, args))
        with self.assertRaises(ValueError):
            member.command(job, args + ["--candidate"])
        job.update(track="attention", launcher="bundle.py")
        self.assertNotIn("--candidate", member.command(job, args))
        job.update(chip="tiangai150", launcher="owner.sh")
        self.assertEqual(member.command(job, ["test", "--expect", "new"])[2:], ["develop", "--expect", "new"])
        job["mode"] = "baseline"
        self.assertEqual(member.command(job, ["test"])[2], "reproduce")
        job.update(chip="kunlun_p800", launcher="p800/replay.sh")
        self.assertEqual(member.command(job, ["tail", "timing", "/d"]), ["bash", "p800/tail.sh", "timing", "/d"])

    def test_moe_stale_command_directs_member_to_pack(self):
        rel = Path("research/ascend_910c/moe/analysis/owner_kit.py")
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            script = folder / "src" / rel
            script.parent.mkdir(parents=True)
            script.write_bytes((ROOT / rel).read_bytes())
            receipt = dict(chip="ascend_910c", track="moe", mode="candidate")
            (folder / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")
            target = folder / "kit.tgz"
            proc = subprocess.run([sys.executable, "-B", str(script), str(target)],
                                  capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("../run.py pack OUTPUT", proc.stderr)
            self.assertFalse(target.exists())

    def test_p800_joins_by_physical_address(self):
        table = "| 7 P800 OAM N/A | 00000000:2A:00.0 N/A |\n| 0 P800 OAM N/A | 00000000:03:00.0 N/A |"
        listing = "XPU 0: P800 OAM (UUID: first)\nXPU 7: P800 OAM (UUID: selected)"
        self.assertEqual(member.card_uuid("0000:2a:00.0", table, listing), "selected")
        for invalid in ("", table + "\n" + table):
            with self.assertRaises(ValueError):
                member.card_uuid("0000:2a:00.0", invalid, listing)
        with self.assertRaises(ValueError):
            member.card_uuid("0000:2a:00.0", table, listing.splitlines()[0])

    def test_p800_legacy_restore_is_blocked_in_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "src"
            (root / "benchmarks").mkdir(parents=True)
            (root / "baselines").mkdir()
            (root.parent / "receipt.json").write_bytes(b'{"mode":"candidate"}')
            (root / "baselines/qwen3_30b_w8a8.json").write_bytes(b'{"platforms":{"kunlun_p800":{}}}')
            script = root / "benchmarks/replay.py"
            script.write_bytes((ROOT / "benchmarks/replay.py").read_bytes())
            proc = subprocess.run([sys.executable, "-B", str(script), "kunlun_p800"],
                                  capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("../run.py prepare", proc.stderr)

    def test_r44_control_and_new_history_are_independent(self):
        launcher = (b"old=e4-vendor-join-epi-g1x0\nh=e4-vendor-join-k3-v3-epi-g1x0\n"
                    b"double=${h/-k3-v3-/-}\n")
        option = "e4-vendor-join-k3-v3-new-epi-g1x0"
        active = ws.history_variant(launcher, option)
        self.assertEqual(active, launcher + f"h={option}\n".encode())
        for invalid in ("foo", option + ";false", option.replace("vendor-", ""),
                        option.replace("k3-v3-new-", ""), option.replace("v3", "v2")):
            with self.assertRaises(ValueError):
                ws.history_variant(launcher, invalid)
        with self.assertRaises(ValueError):
            ws.history_variant(launcher.replace(b"double=", b"previous="), option)

    def test_reject_stale_but_internally_consistent_s5000_build(self):
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            (tree / "replay.sh").write_text("h=e4-demo\n", encoding="utf8")
            built = tree / "kernels/e4-demo"
            built.mkdir(parents=True)
            content = {"w8a8.mu": b"original", "candidate.so": b"code"}
            for name, blob in content.items():
                (built / name).write_bytes(blob)
            (built / "build.json").write_text(json.dumps(
                {k: hashlib.sha256(v).hexdigest() for k, v in content.items()}), encoding="utf8")
            for generated in (b"original", b"new candidate"):
                def produce(args, **kwargs):
                    if args[0] == "bash":
                        Path(args[-1]).mkdir()
                    else:
                        (Path(args[-2]) / "w8a8.mu").write_bytes(generated)
                args = (tree, {"launcher": "replay.sh"}, {"PV_SCRATCH": str(tree)})
                with patch("subprocess.run", side_effect=produce):
                    if generated == b"original":
                        member.check_history(*args)
                    else:
                        with self.assertRaisesRegex(ValueError, "Wrong R44 build"):
                            member.check_history(*args)

    def test_musa_archive_rejects_extra_or_stale_imports(self):
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            path = tree / "generate.py"
            path.write_bytes(b"v = 3\n")
            job = dict(mode="candidate", archive={path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
            member.verify(tree, job)
            (tree / "override.py").write_bytes(b"")
            with self.assertRaises(ValueError):
                member.verify(tree, job)
            (tree / "override.py").unlink()
            path.write_bytes(b"v = 2\n")
            with self.assertRaises(ValueError):
                member.verify(tree, job)

    def test_git_receipt_rejects_fallback_and_local_edits(self):
        job = dict(mode="baseline", snapshot="pin", staged="different")
        with self.assertRaisesRegex(ValueError, "Frozen"):
            member.verify(ROOT, job)
        job.update(mode="candidate", staged="pin")
        with patch("subprocess.check_output", side_effect=["pin", " M kernel.py"]):
            with self.assertRaisesRegex(ValueError, "clean"):
                member.verify(ROOT, job)

    def test_each_workflow_has_a_current_guide(self):
        for chip in ("ascend_910c", "kunlun_p800", "tiangai150", "mthreads_s5000"):
            config = json.loads((ROOT / "recipes/qwen3_30b_a3b/pipelines" / (chip + ".json")).read_bytes())
            guide = (ROOT / config["member_guide"]).read_text(encoding="utf-8")
            for key in ("--baseline", "--develop", "run.py"):
                self.assertIn(key, guide)


if __name__ == "__main__":
    unittest.main()
