"""Offline consistency and negative controls over the redacted experiment."""
import json
from pathlib import Path
import unittest

import research_check as check

EV = Path(__file__).with_name("evidence")


def load(name):
    return json.loads((EV / (name + ".json")).read_bytes())


def read(tail):
    return load("m183r" + tail)


class Records(unittest.TestCase):
    def test_independent(self):
        result = check.check(EV, "independent")
        self.assertEqual(result["independent"]["same_outputs"], 384)
        self.assertTrue(result["independent"]["positive_by_shard"])

    def test_new_capture_and_recompile(self):
        reports = [read("selection"), read("op-op"), read("rebuild"),
                   {k: read("c" + k + "-op") for k in ("op", "dec", "co")}]
        self.assertIn("swiglu", check.audit_rebuild(*reports))
        reports[2]["records"]["op"][1] = reports[2]["records"]["op"][0]
        with self.assertRaises(AssertionError):
            check.audit_rebuild(*reports)

    def test_smallest_bundle(self):
        result = check.check(EV, "primary")
        self.assertEqual(result["primary"]["same_outputs"], 384)
        self.assertLess(result["peak_l2"], .01)
        self.assertNotIn("independent", result)

    def test_binding_distinct_from_canonical_stamp(self):
        older = load("m140selection")
        self.assertEqual(check.registration_sha(older), load("m140deploy")["binding"]["registration"])
        self.assertNotEqual(check.registration_sha(older), check.stamp(older))

    def test_other_code_and_other_panel(self):
        reports = [read(s) for s in ("selection", "ab", "op-op", "dec-op", "co-op", "co-elf")]
        reports[1]["projection_audit"]["binaries"]["gate"]["sha256"] = "0" * 64
        with self.assertRaises(AssertionError):
            check.audit_operator(*reports)
        with self.assertRaises(AssertionError):
            check.audit_panel(reports[0], read("d-aggregate"), read("drobust"), "independent")

    def test_side_effects(self):
        reports = [read("selection"), read("dev"), load("m191-witness")]
        reports[2]["unequal_words"]["product"] += 1
        with self.assertRaises(AssertionError):
            check.audit_observer(*reports)
        timing = read("d-aggregate")
        timing["summary"]["shards_ms"][-1] += .1
        with self.assertRaises(ValueError):
            check.audit_panel(reports[0], timing, read("drobust"), "primary")


if __name__ == "__main__":
    unittest.main()
