"""Exercise the handoff adapter with a temporary Git repo and a live candidate."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import pipeline_workspace as ws


class StagingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = self.base / "dev"
        self.repo.mkdir()
        self.git("init", "--template=", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Fixture")
        self.git("config", "commit.gpgsign", "false")
        (self.repo / "guide").write_bytes(b"guide")
        (self.repo / "old").mkdir()
        (self.repo / "old/run.py").write_bytes(b"import op")
        (self.repo / "old/op.py").write_bytes(b"v = 1\n")
        self.pin = self.commit("base")
        self.entry = dict(commit=self.pin, launcher="old/run.py", edit="old/op.py",
                          guide="guide")
        self.config = dict(attention=self.entry, workspace=dict(
            directory="version", runtime=self.pin, maps={"": "old"}, files={"": ["op.py"]}))
        self.op = self.repo / "src/lowbit_ops/backends/chip/version/op.py"
        self.op.parent.mkdir(parents=True)
        self.op.write_bytes(b"v = 1\n")
        self.rev = self.commit("integration")
        self.job = self.base / "job"

    def git(self, *args, **kw):
        return ws.run(self.repo, *args, **kw)

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def deploy(self):
        return ws.export(self.repo, "chip", "attention", self.config, self.entry, self.job)

    def test_exact_source_is_an_unmodified_release(self):
        record = self.deploy()
        self.assertEqual(record["staged"], self.pin)
        self.assertEqual(record["source"], self.rev)
        self.assertEqual(json.loads((self.job / "receipt.json").read_bytes()), record)
        self.assertFalse(ws.run(self.job / "src", "remote"))
        self.assertFalse(ws.run(self.job / "src", "branch", "--show-current"))
        with self.assertRaises(ValueError):
            self.deploy()

    def test_edit_reaches_runtime_head_without_modifying_source(self):
        code = b"v = 2\n"
        self.op.write_bytes(code)
        with self.assertRaisesRegex(ValueError, "clean"):
            self.deploy()
        self.assertFalse(self.job.exists())
        new = self.commit("new op")
        record = self.deploy()
        self.assertNotEqual(record["staged"], self.pin)
        self.assertEqual(record["source"], new)
        self.assertEqual(record["files"]["old/op.py"]["sha256"], hashlib.sha256(code).hexdigest())
        self.assertEqual(ws.run(self.job / "src", "show", "HEAD:old/op.py", binary=True), code)
        self.assertEqual(self.git("rev-parse", "HEAD"), new)
        self.assertEqual(self.git("show", self.pin + ":old/op.py", binary=True), b"v = 1\n")

    def test_baseline_excludes_candidate_edits(self):
        self.op.write_bytes(b"v = 2\n")
        self.commit("candidate")
        record = ws.export(self.repo, "chip", "attention", self.config, self.entry,
                           self.job, baseline=True)
        self.assertEqual(record["staged"], self.pin)
        self.assertEqual(record["mode"], "baseline")
        self.assertEqual((self.job / "src/old/op.py").read_bytes(), b"v = 1\n")

    def test_track_runtime_overrides_the_shared_checkout_only_for_moe(self):
        (self.repo / "moe").mkdir()
        (self.repo / "moe/run.py").write_bytes(b"import tile\n")
        (self.repo / "moe/tile.py").write_bytes(b"value = 1\n")
        measured = self.commit("measured MoE implementation")
        (self.repo / "guide").write_bytes(b"MoE guide\n")
        snapshot = self.commit("report after measurement")
        entry = dict(commit=snapshot, launcher="moe/run.py", edit="moe/tile.py", guide="guide",
                     dependencies=[dict(commit=measured)],
                     workspace=dict(runtime=measured, directory="v2", maps={"": "moe"}, files={"": ["tile.py"]}))
        self.config["moe"] = entry
        tile = self.op.parent.parent / "v2/tile.py"
        tile.parent.mkdir()
        tile.write_bytes(b"value = 2\n")
        rev = self.commit("port change")
        paths = ws.mapping("chip", self.config, entry)
        rel = tile.relative_to(self.repo).as_posix()
        self.assertEqual(ws.validate_pins(self.repo, self.config, paths, entry), [rel])
        frozen = ws.export(self.repo, "chip", "moe", self.config, entry,
                           self.base / "frozen", baseline=True)
        self.assertEqual((frozen["runtime"], frozen["staged"], frozen["files"]),
                         (measured, measured, {}))
        self.assertEqual((self.base / "frozen/GUIDE.md").read_bytes(), b"MoE guide\n")
        self.assertEqual((self.base / "frozen/src/moe/tile.py").read_bytes(), b"value = 1\n")
        changed = ws.export(self.repo, "chip", "moe", self.config, entry, self.base / "next")
        self.assertEqual((changed["source"], changed["snapshot"], changed["runtime"]),
                         (rev, snapshot, measured))
        self.assertEqual(set(changed["files"]), {"moe/tile.py"})
        self.assertNotEqual(changed["staged"], measured)
        self.assertEqual(ws.run(self.base / "next/src", "show", "HEAD:moe/tile.py"), "value = 2")
        attention = self.deploy()
        self.assertEqual((attention["runtime"], attention["staged"]), (self.pin, self.pin))
        self.assertFalse((self.job / "src/moe").exists())
        self.assertEqual(set(attention["files"]), {"old/op.py"})

    def test_track_runtime_cannot_borrow_another_tracks_pin(self):
        entry = dict(self.entry, commit=self.rev, workspace=self.config["workspace"])
        for options in (self.config["workspace"], None, {}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ws.mapping("chip", self.config, dict(entry, workspace=options))

    def test_development_files_require_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "supported development"):
            ws.export(self.repo, "chip", "attention", self.config, self.entry, self.job, develop=True)
        extra = self.op.with_name("policy.py")
        extra.write_bytes(b"new_policy = True\n")
        opts = self.config["workspace"]
        opts["files"][""].append(extra.name)
        opts.update(develop_only=["old/policy.py"], develop_guide="new.md")
        (self.repo / "new.md").write_text("Policy proof", encoding="utf8")
        self.commit("add proof adapter")
        with self.assertRaisesRegex(ValueError, "without --baseline"):
            ws.export(self.repo, "chip", "attention", self.config, self.entry, self.job,
                      baseline=True, develop=True)
        for mode in ("baseline", "candidate", "develop"):
            out = self.base / mode
            proof = ws.export(self.repo, "chip", "attention", self.config, self.entry, out,
                              baseline=mode == "baseline", develop=mode == "develop")
            dev = mode == "develop"
            self.assertEqual(proof.get("development", False), dev)
            self.assertEqual(proof["staged"] != self.pin, dev)
            self.assertEqual("old/policy.py" in proof["files"], dev)
            self.assertEqual((out / "src/old/policy.py").is_file(), dev)
            self.assertEqual("Policy proof" in (out / "GUIDE.md").read_text(), dev)

    def test_new_registered_t150_extension_reaches_runtime_commit(self):
        options = self.config["workspace"]
        ext = self.op.parent / "extensions/helper.py"
        ext.parent.mkdir()
        ext.write_bytes(b"stages = 2\n")
        options["maps"]["extensions"] = "old/extensions"
        options["files"]["extensions"] = ["helper.py"]
        self.commit("register an imported helper")
        receipt = self.deploy()
        self.assertIn("old/extensions/helper.py", receipt["files"])
        self.assertEqual(ws.run(self.job / "src", "show", "HEAD:old/extensions/helper.py"), "stages = 2")

    def test_no_links_or_parent_escape_for_new_modules(self):
        with self.assertRaises(ValueError):
            ws.install_target(self.repo, "../outside/probe.py", b"")
        try:
            (self.repo / "link").symlink_to(self.repo / "old", target_is_directory=True)
        except OSError:
            self.skipTest("symbolic links unavailable")
        with self.assertRaises(ValueError):
            ws.install_target(self.repo, "link/extra/probe.py", b"")
        self.assertFalse((self.repo / "old/extra").exists())

    def test_inventory_rejects_unknown_files_and_targets(self):
        extra = self.op.with_name("unused.py")
        extra.touch()
        self.commit("extra file")
        with self.assertRaisesRegex(ValueError, "unregistered files.*unused.py"):
            self.deploy()
        opts = self.config["workspace"]
        opts["files"][""].append(extra.name)
        opts.update(develop_only=["old/other.py"])
        with self.assertRaisesRegex(ValueError, "develop_only"):
            self.deploy()
        self.assertFalse(self.job.exists())

    def test_strict_checkout_has_no_git_metadata_inside_source(self):
        self.config["separate_git_dir"] = True
        self.op.write_bytes(b"v = 2\n")
        self.commit("candidate")
        for baseline in (True, False):
            dest = self.base / ("reference" if baseline else "candidate")
            proof = ws.export(self.repo, "chip", "attention", self.config, self.entry,
                              dest, baseline=baseline)
            src = dest / "src"
            self.assertTrue((src / ".git").is_file())
            self.assertEqual(ws.run(src, "rev-parse", "HEAD"), proof["staged"])
            self.assertEqual(ws.run(src, "status", "--porcelain"), "")
            names = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
            self.assertEqual(names - {".git"}, set(ws.run(src, "ls-files").splitlines()))
            self.assertEqual(Path(ws.run(src, "rev-parse", "--absolute-git-dir")).resolve(),
                             (dest / ".stage-git").resolve())
            ws.run(src, "worktree", "add", "-q", "--detach", dest / "ref", self.pin)
            self.assertEqual(ws.run(dest / "ref", "rev-parse", "HEAD"), self.pin)

    def test_unsafe_target_and_wrong_base_are_rejected(self):
        self.config["workspace"]["maps"][""] = "../shared"
        with self.assertRaises(ValueError):
            self.deploy()
        self.config["workspace"]["runtime"] = "HEAD"
        with self.assertRaises(ValueError):
            self.deploy()
        self.assertFalse(self.job.exists())

    def test_missing_activation_source_never_falls_back(self):
        self.op.rename(self.op.with_name("different.py"))
        self.commit("remove op")
        with self.assertRaisesRegex(ValueError, "missing mapped entry"):
            self.deploy()
        self.assertFalse(self.job.exists())

    def test_parent_relative_dest_and_symlink_leaf(self):
        self.job = self.repo / ".." / "candidate"
        self.assertEqual(self.deploy()["staged"], self.pin)
        self.assertTrue((self.base / "candidate/src/old/op.py").is_file())
        self.job = self.repo / ".." / "dev" / "nested"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.deploy()
        self.job = self.base / "dangling"
        try:
            self.job.symlink_to(self.base / "other", target_is_directory=True)
        except OSError:  # Windows may require permission to create symlinks
            return
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.deploy()
        self.assertFalse((self.base / "other").exists())

    def test_secondary_source_cannot_disappear_or_change_name(self):
        helper = self.op.parent / "helper.py"
        helper.write_bytes(b"x = 1\n")
        self.config["workspace"]["files"][""].append(helper.name)
        paths = ws.mapping("chip", self.config)
        self.commit("include helper")
        ws.validate_pins(self.repo, self.config, paths)
        renamed = helper.with_name("new.py")
        helper.rename(renamed)
        for change in ("rename", "delete"):
            if change == "delete":
                renamed.unlink()
            self.commit(change)
            with self.assertRaisesRegex(ValueError, "old/helper.py"):
                ws.validate_pins(self.repo, self.config, paths)
            with self.assertRaisesRegex(ValueError, "old/helper.py"):
                self.deploy()
            self.assertFalse(self.job.exists())

    def test_native_checkout_preserves_current_commit(self):
        self.config.pop("workspace")
        record = self.deploy()
        self.assertEqual(record["staged"], self.rev)
        self.assertEqual(record["files"], {})

    def test_mixed_endings_preserve_raw_bytes(self):
        content = b"one\r\ntwo\n"
        path = self.repo / "old/unrelated.py"
        path.write_bytes(content)
        self.commit("raw archive")
        (self.repo / ".gitattributes").write_text("*.py text eol=lf\n")
        self.git("add", ".gitattributes")
        self.git("commit", "-qm", "historic normalization rule")
        self.assertEqual(ws.protect_mixed_eols(self.repo), 1)
        self.assertEqual(path.read_bytes(), content)
        self.assertFalse(self.git("status", "--porcelain"))
        path.write_bytes(b"changed\n")
        self.assertIn("unrelated.py", self.git("status", "--porcelain"))


if __name__ == "__main__":
    unittest.main()
