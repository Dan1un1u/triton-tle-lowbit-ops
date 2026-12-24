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
