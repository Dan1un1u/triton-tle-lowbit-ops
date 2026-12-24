"""CPU-only tests for the opt-in C8/Orbit crossover and its evidence."""

from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "research/ascend_910c/c8_orbit"


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class OrbitPort(unittest.TestCase):
    def test_stripes(self):
        for context in (16384, 24576, 32768):
            for lo in range(context - 8192, context, 64):
                for band in (0, lo // 512):
                    # A stripe may be omitted only when every key is future for all rows.
                    live = [i for i in range(4) if 512 * band + 128 * i < lo + 64]
                    self.assertEqual(
                        live, list(range((min(512, lo + 64 - band * 512) + 127) // 128))
                    )
        zw = module("zw_schedule")
        out = zw.trim(
            "        copy_ubuf_to_gm(dst + sub * 8192, x, 0, 4, 512, 0, 512);"
        )
        self.assertIn("stripes, 512, 0, 512", out)
        with self.assertRaises(ValueError):
            zw.trim(out)

    def test_l1_lifetime(self):
        # Cache one 512x128 byte tile for K and V of both KV heads, once per site.
        ranges = set()
        for head in range(2):
            for base in (262144, 393216):
                for stripe in range(4):
                    start = base + head * 65536 + stripe * 16384
                    self.assertTrue(262144 <= start < 524288 and start % 16384 == 0)
                    ranges.add(start)
        self.assertEqual(len(ranges), 16)
        for site in range(24):
            ids = range(site, 1024, 24)
            self.assertEqual([x for x in ids if x < 24], [site])

    def test_schedule_evidence(self):
        data = json.loads((ROOT / "evidence/operator.json").read_text())
        for label, g in data["orbit"].items():
            key = "var1" if label == "68" else "var3"
            self.assertNotEqual(g["recipes"]["var0"]["sha"], g["recipes"][key]["sha"])
            self.assertEqual({row["rank"] for row in g["rows"]}, {0, 1})
            for row in g["rows"]:
                self.assertEqual(row["cases_bitwise_equal"], 3)
                checks = [
                    x
                    for x in data["torch"]
                    if x["rank"] == row["rank"]
                    and x["context"] == g["context"]
                    and x["sha"] == g["recipes"][key]["sha"]
                ]
                self.assertEqual(len(checks), 1)
                self.assertEqual(checks[0]["elements"], 8192 * 16 * 128)
                self.assertLess(checks[0]["l2"], 0.01)

    def test_mask_mismatch_rejected(self):
        reduce = module("summary")
        inputs = {
            "completed": True,
            "config": {"variants": {"var0": {}, "var1": {}}},
            "ranks": {
                "0": {
                    "normal": {
                        "var0": {"bits": "a", "mask_bits": "x"},
                        "var1": {"bits": "a", "mask_bits": "y"},
                    }
                },
                "1": {},
            },
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "panel.json"
            path.write_text(json.dumps(inputs))
            with self.assertRaises(AssertionError):
                reduce.graph(path, "var1")


    def test_paired_dispatch_and_provenance(self):
        ev = ROOT / "evidence"
        ab = json.loads((ev / "paired.json").read_text())
        op = json.loads((ev / "operator.json").read_text())["orbit"]["68"]
        self.assertEqual(ab["config"]["panel"], op["report"])
        self.assertEqual(ab["board"], op["board"])
        self.assertEqual(ab["exact_tensors_and_masks"], 288)
        self.assertEqual(ab["changed_tensors"], 216)
        self.assertEqual(ab["order"], [["base", "zw"], ["zw", "base"]] * 12)
        for key, var, role in [("base", "var0", "original"), ("zw", "var1", "candidate")]:
            sha = op["recipes"][var]["sha"]
            self.assertEqual(ab["config"][role], sha)
            self.assertEqual(len(ab[key]["hits"]), 2)
            for hit in ab[key]["hits"]:
                self.assertEqual(hit[sha], 108)
                self.assertEqual(sum(hit.values()), 144)
            self.assertEqual(len(ab[key]["times_ms"]), 24)
