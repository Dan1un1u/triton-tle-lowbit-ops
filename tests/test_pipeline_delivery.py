"""Offline release checks. Run on a full checkout with the upstream tags."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import pipeline


def has_object(ref):
    return subprocess.run(["git", "cat-file", "-e", ref + "^{commit}"], cwd=ROOT,
                          stderr=subprocess.DEVNULL).returncode == 0


class DeliveryTest(unittest.TestCase):
    @unittest.skipUnless(has_object("refs/tags/archive/910c-orbit-feb8d43"),
                         "fetch the Orbit tag for packaging")
    def test_240_is_recoverable_without_leader_history(self):
        script = ROOT / "research/ascend_910c/moe/analysis/owner_kit.py"
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("240", "candidate"):
                path = Path(tmp) / (mode + ".tgz")
                args = [sys.executable, "-B", str(script), str(path)]
                if mode == "candidate":
                    args.append("--candidate")
                subprocess.run(args, cwd=ROOT, check=True, stdout=subprocess.PIPE)
                with tarfile.open(path) as outer:
                    meta = json.loads(outer.extractfile("kit.json").read())
                    self.assertEqual(meta["mode"], mode)
                    raw = outer.extractfile("moe-live.tgz").read()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["members"]["moe-live.tgz"])
                with tarfile.open(fileobj=io.BytesIO(raw)) as live:
                    contents = live.extractfile("sources.json").read()
                    self.assertEqual(hashlib.sha256(contents).hexdigest(), meta["manifest"])
                    spec = json.loads(contents)
                    if mode == "240":
                        self.assertEqual(meta["manifest"],
                                         "4e0ce7ab57f1ab0f33c1dfb6d17d33c43eb3f2d8ab6e1c1e9ad7d065e8d6a2e1")
                    else:
                        self.assertEqual(spec["commit"], pipeline.git("rev-parse", "HEAD"))
                    self.assertEqual(set(live.getnames()), set(spec["files"]) | {"sources.json"})
                    for name, expected in spec["files"].items():
                        self.assertEqual(hashlib.sha256(live.extractfile(name).read()).hexdigest(),
                                         expected, name)

    def test_both_tracks_have_a_real_editable_entry(self):
        configs = pipeline.catalog()
        for chip, config in configs.items():
            for track, entry in pipeline.profiles(config):
                if entry["status"] == "in_progress":
                    continue
                edit = pipeline.workspace.editable(chip, config, entry)
                with self.subTest(chip=chip, track=track):
                    self.assertTrue((ROOT / edit).is_file())
                    paths = pipeline.workspace.mapping(chip, config, entry)
                    if paths:
                        options = pipeline.workspace.layout(config, entry)
                        selected = pipeline.workspace.registered_sources(ROOT, paths, options)
                        if options.get("develop_only"):
                            self.assertTrue((ROOT / options["develop_guide"]).is_file())
                            self.assertNotIn(entry["edit"], options["develop_only"])
                        self.assertEqual(selected[entry["edit"]][0], str(edit))

    def test_no_promotion_of_disabled_moe_routes(self):
        for chip, config in pipeline.catalog().items():
            if config["moe"].get("status") == "in_progress":
                with self.subTest(chip=chip):
                    self.assertEqual(config["moe"], {"status": "in_progress"})


if __name__ == "__main__":
    unittest.main()
