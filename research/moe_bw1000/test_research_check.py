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
    def test_wrong_candidate_on_an_otherwise_valid_panel(self):
        with self.assertRaises(AssertionError):
            check.audit_panel(read("selection"), read("d-aggregate"),
                              read("drobust"), "primary", "p_duet+cross")

    def test_no_private_fields_in_exports(self):
        import tempfile
        from collect_report import clean_write
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"aggregate.json"
            for key in ("prompt_text","output_text","token_ids"):
                with self.assertRaises(ValueError):
                    clean_write(path,{key:[]})
                self.assertFalse(path.exists())
            clean_write(path,{"count":192})
            with self.assertRaises(FileExistsError):
                clean_write(path,{"count":191})

    def test_single_copy_and_costs(self):
        result = check.check(EV)
        self.assertEqual(result["through"], "rebuild")
        self.assertIn("wall_s", result["clean_single_ms"])
        self.assertEqual(len(result["resources"]["sampled_max_mib"]), 3)
        self.assertGreater(result["resources"]["build_and_isa_s"], 0)

    def test_mixed_telemetry_and_incomplete_coverage(self):
        receipts = [read(s) for s in ("selection", "deploy", "-formal-cost", "-sensors")]
        check.audit_resources(*receipts)
        sensors = receipts[-1]
        sensors["m183rdeploy"]["trace"] = sensors["m183rdpair"]["trace"]
        with self.assertRaises(AssertionError):
            check.audit_resources(*receipts)
        receipts[-1] = read("-sensors")
        receipts[2]["runs"]["m183rdeploy"]["packing"]["extra_allocated"] = 9 * 1024**3
        with self.assertRaises(AssertionError):
            check.audit_resources(*receipts)
        base = [receipts[0], read("d-aggregate")]
        for field in ("correct", "mean_ms", "domains"):
            solo = read("deploy")
            solo["checked"]["standalone"][field].popitem()
            with self.assertRaises(AssertionError):
                check.audit_replica(*base, solo)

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
