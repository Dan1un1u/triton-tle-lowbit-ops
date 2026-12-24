"""Offline guards for the two 910C member workflows."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "research/ascend_910c/c8_orbit"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


zw = load("zw_schedule")
with patch.dict(sys.modules, {"zw_schedule": zw}):
    paired = load("paired")


class Member(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = Path(d.name)
        (self.p / "input").mkdir()
        (self.p / "report.json").write_text("{}")
        self.panel = paired.digest(self.p / "report.json")
        self.data = {"sha256": {}}
        for role in ("var0", "var1"):
            obj = self.p / "input" / (role + ".o")
            obj.write_bytes(role.encode())
            self.data["sha256"][role] = paired.digest(obj)
        self.a, self.b = self.data["sha256"].values()
        self.proof(0)
        self.proof(1)

    def proof(self, rank, /, **kwargs):
        v = dict(
            rank=rank,
            panel=self.panel,
            sha=self.b,
            l2=0.001,
            context=32768,
            elements=16777216,
        )
        v.update(kwargs)
        (self.p / f"graph68-r{rank}.json").write_text(json.dumps(v))

    def verify(self, mode="develop", a=None, b=None):
        with (
            patch.object(paired, "BASE", a or "stock"),
            patch.object(paired, "CAND", b or self.a),
        ):
            return paired.verify(self.data, self.p, mode, self.p)

    def test_pins_are_role_specific(self):
        self.assertEqual(self.verify(), (self.a, self.b))
        self.assertEqual(self.verify("reproduce", self.a, self.b), (self.a, self.b))
        with self.assertRaises(AssertionError):
            self.verify("reproduce", self.a, "other")
        with self.assertRaises(AssertionError):
            self.verify(b="other")

    def test_real_candidate_required(self):
        (self.p / "input/var1.o").write_bytes(b"var0")
        self.data["sha256"]["var1"] = self.a
        with self.assertRaisesRegex(ValueError, "Unchanged"):
            self.verify()

    def test_stale_or_incomplete_proof(self):
        for changes in (
            dict(panel="old"),
            dict(rank=0),
            dict(sha="stale"),
            dict(l2=0.01),
            dict(l2=float("nan")),
            dict(elements=1),
            dict(context=16384),
        ):
            with self.subTest(changes=changes):
                self.proof(1, **changes)
                with self.assertRaises(AssertionError):
                    self.verify()

    def test_changed_object_after_measurement(self):
        for role in ("var0", "var1"):
            obj = self.p / "input" / (role + ".o")
            obj.write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                self.verify()
            obj.write_bytes(role.encode())

    def test_copy_only_kernel_sources(self):
        script = self.p / "run-c8-paged-int8-pv-build.sh"
        script.write_bytes(b"pinned")
        for name in zw.FILES:
            (self.p / name).touch()
        zw.copy_candidate(self.p)
        for name in zw.FILES:
            self.assertEqual(
                (self.p / name).read_bytes(), (ROOT / "candidate" / name).read_bytes()
            )
        self.assertEqual(script.read_bytes(), b"pinned")

    def test_recorded_member_workflows(self):
        from statistics import median

        repo = ROOT / "evidence"
        example = json.loads((repo / "window.json").read_text())["recipes"]["var2"][
            "sha"
        ]
        self.assertNotEqual(example, paired.CAND)
        for record, mode, orig, cand in [
            ("repro1", "reproduce", paired.BASE, paired.CAND),
            ("dev2", "develop", paired.CAND, example),
        ]:
            data = json.loads((repo / (record + ".json")).read_text())
            g = data["graph68"]
            j = data["paired"]
            cfg = j["config"]
            self.assertEqual(
                (cfg["workflow"], cfg["original"], cfg["candidate"]), (mode, orig, cand)
            )
            self.assertEqual(
                [g["recipes"][v]["sha"] for v in ("var0", "var1")], [orig, cand]
            )
            self.assertEqual(g["report"], cfg["panel"])
            self.assertEqual((g["board"], cfg["board"], j["board"]), (7, 7, 7))
            self.assertEqual(j["dies"], [14, 15])
            self.assertEqual(
                (j["exact_tensors_and_masks"], j["changed_tensors"], j["free_equal"]),
                (288, 216, 6),
            )
            self.assertEqual(j["order"], [["base", "zw"], ["zw", "base"]] * 12)
            for rank in range(2):
                proof = data[f"graph68-r{rank}"]
                self.assertEqual(
                    (proof["rank"], proof["sha"], proof["panel"]),
                    (rank, cand, g["report"]),
                )
                self.assertLess(proof["l2"], 0.01)
                row = g["rows"][rank]
                self.assertEqual(
                    (row["rank"], row["rounds"], row["cases_bitwise_equal"]),
                    (rank, 96, 3),
                )
                for arm, sha in (("base", orig), ("zw", cand)):
                    hits = j[arm]["hits"][rank]
                    self.assertEqual((hits[sha], sum(hits.values())), (108, 144))
            for idx, field in enumerate(("prefill_s", "decode_s", "wall_s")):
                values = [
                    [r[idx] for r in j[arm]["times_ms"]] for arm in ("base", "zw")
                ]
                for arm, times in zip(("base", "zw"), values):
                    self.assertEqual(len(times), 24)
                    self.assertAlmostEqual(
                        median(times), j[arm]["medians_ms"][field], delta=1e-5
                    )
                saved = [a - b for a, b in zip(*values)]
                self.assertAlmostEqual(
                    median(saved),
                    j["paired_stats"][field]["median_saved_ms"],
                    delta=2e-5,
                )
