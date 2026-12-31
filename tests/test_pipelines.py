"""Host-only selection checks, including an actual Git worktree with no remote."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lowbit_ops.pipelines import prefill_steps

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pipeline_cli", ROOT / "benchmarks/pipeline.py")
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class PipelineTests(unittest.TestCase):
    def test_stages_and_families(self):
        configs = app.catalog()
        self.assertEqual({chip for chip, c in configs.items() if c["family"] == "npu"},
                         {"ascend_910c", "kunlun_p800"})
        for chip, config in configs.items():
            with self.subTest(chip=chip):
                self.assertIn(config["attention"]["status"], ("main", "handoff", "research"))
                steps = prefill_steps(32768, config["layer_chunk"], 8192)
                count = 1 if chip == "ascend_910c" else 4
                self.assertEqual([s.routed_rows(8) for s in steps], [262144 // count] * count)
                self.assertEqual(config["tp"], 2 if chip in ("ascend_910c", "tiangai150") else 1)

    def test_ragged_prefill(self):
        steps = prefill_steps(19, 10, 4)
        self.assertEqual([s.attention_kv_lengths for s in steps], [(4, 8, 10), (14, 18, 19)])
        self.assertEqual(steps[1].routed_rows(3), 27)
        with self.assertRaises(ValueError):
            prefill_steps(10, 0, 4)
        with self.assertRaises(ValueError):
            steps[0].routed_rows(0)

    def test_joint_and_separate_launchers(self):
        configs = app.catalog()
        t = dict(app.profiles(configs["tiangai150"]))
        self.assertEqual(t["attention"]["launcher"], t["moe"]["launcher"])
        self.assertNotEqual(t["attention"]["edit"], t["moe"]["edit"])
        a = dict(app.profiles(configs["ascend_910c"]))
        self.assertNotEqual(a["attention"]["launcher"], a["moe"]["launcher"])

    def test_bw1000_moe_and_attention_are_independent(self):
        chip = "hygon_bw1000"
        config = app.catalog()[chip]
        self.assertTrue(config["separate_git_dir"])
        tracks = dict(app.profiles(config))
        for track, version, status, runtime, edit in (
            ("attention", "S296", "handoff", "bb1be271", "s296/pv_wave.hip"),
            ("moe", "M260", "research", "857035f8", "m260/ffn_hcu_hints.py"),
        ):
            with self.subTest(track=track):
                entry = tracks[track]
                self.assertEqual((entry["version"], entry["status"]), (version, status))
                self.assertEqual(app.workspace.layout(config, entry)["runtime"][:8], runtime)
                path = app.workspace.editable(chip, config, entry)
                self.assertEqual(str(path), f"src/lowbit_ops/backends/{chip}/{edit}")

    def test_no_implicit_fallback(self):
        with self.assertRaisesRegex(ValueError, "no promoted"):
            app.prepare({"status": "in_progress"}, Path("unused"), None)
        profile = app.catalog()["tiangai150"]["attention"]
        for changed in ({"commit": "HEAD"}, {"launcher": "../loader"}, {"guide": "/bad"},
                        {"ref": "tags/../../other"}, {"edit": "C:/scratch"},
                        {"dependencies": [{"commit": "branch"}]}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                app.validate(dict(profile, **changed))

    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve() / "repository"
            root.mkdir()
            def git(*args):
                return app.git(*args, cwd=root)
            git("init", "-q")
            (root / "entry").write_bytes(b"original\n")
            git("add", "entry")
            git("-c", "user.email=fixture@example.invalid", "-c", "user.name=test",
                "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
            rev = git("rev-parse", "HEAD")
            git("-c", "tag.gpgSign=false", "tag", "known")
            profile = dict(status="handoff", version="test", note="local test", commit=rev,
                           ref="tags/known", **{name: "entry" for name in app.PATHS})
            original_git = app.git
            with patch.object(app, "ROOT", root), patch.object(
                    app, "git", lambda *args, cwd=root: original_git(*args, cwd=cwd)):
                yield root, profile

    def test_new_checkout_preserves_dirty_tree(self):
        with self.fixture() as (root, entry):
            (root / "entry").write_bytes(b"my changes")
            before = app.git("rev-parse", "HEAD")
            for name, branch in (("snapshot", None), ("trial", "backend/test")):
                dest = root.parent / name
                app.prepare(entry, dest, branch)
                self.assertEqual(app.git("branch", "--show-current", cwd=dest), branch or "")
                self.assertEqual(app.git("rev-parse", "HEAD", cwd=dest), before)
                self.assertEqual((dest / "entry").read_bytes(), b"original\n")
                with self.assertRaises(ValueError):
                    app.prepare(entry, dest, None)
            self.assertEqual((root / "entry").read_bytes(), b"my changes")
            self.assertEqual(app.git("rev-parse", "HEAD"), before)

    def test_release_history_and_ported_delta(self):
        with self.fixture() as (root, entry):
            # The same file can be ported without making a release commit an ancestor.
            def commit(text, message):
                (root / "entry").write_bytes(text)
                app.git("add", "entry")
                app.git("-c", "user.email=test@example.invalid", "-c", "user.name=test",
                        "-c", "commit.gpgsign=false", "commit", "-qm", message)
                return app.git("rev-parse", "HEAD")

            base = entry["commit"]
            pin = commit(b"version\n", "old release")
            config = dict(family="gpu", tp=1, layer_chunk=8192,
                          attention=dict(entry, commit=pin), moe={"status": "in_progress"})
            head = commit(b"candidate\n", "trial")
            with self.assertRaisesRegex(ValueError, "port the delta"):
                app.review_range(base, head, {"test": config})
            app.git("switch", "--detach", base)
            ported = commit(b"candidate\n", "port only")
            app.review_range(base, ported, {"test": config})
            app.review_range(pin, head, {"test": config})

    def test_missing_or_unsafe_checkout(self):
        with self.fixture() as (root, entry):
            dest = root.parent / "unused"
            for branch in ("main", "handoff/team", "backend/../main", "-f"):
                with self.assertRaises(ValueError):
                    app.prepare(entry, dest, branch)
            with self.assertRaises(ValueError):
                app.prepare(entry, root / "nested", None)
            for change in ({"commit": "f"*40}, {"ref":"tags/missing"}, {"evidence":"absent"},
                           {"dependencies":[{"commit":"0"*40}]}):
                with self.assertRaises(ValueError):
                    app.prepare(dict(entry, **change), dest, None)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
