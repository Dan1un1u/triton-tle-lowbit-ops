"""CPU-only tests. A shallow checkout does not need the research history."""

import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1] / "benchmarks/kunlun_p800"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import review_accuracy as review


def requests():
    # Four slots, unequal task sizes. EF order differs across requests.
    rows = []
    for i, task in enumerate(("hotpot", "squad", "lookup", "lookup")):
        for a in ("ABEF" if i % 2 else "ABFE"):
            rows.append(dict(case=str(i), task=task, page=str(i), slot=str(i), seq=str(i),
                             run="fresh" + ("EF" if a in "EF" else a), arm=a, phase="main",
                             input_sha256=f"input-{i}", replays="127", table=review.TABLES[a],
                             correct=str(int((i, a) in ((0, "E"), (2, "F")))),
                             prefill_s="2", decode_s="1", wall_s="3.5" if a == "F" else "4"))
    return rows


class AccuracyReviewTest(unittest.TestCase):
    sizes = {"hotpot": 1, "squad": 1, "lookup": 2}

    def test_equal_task_weight_and_paired_wall_times(self):
        stats, flips, faster = review.compare(reversed(requests()), self.sizes)
        self.assertAlmostEqual(stats["E"][1], 1 / 3)
        self.assertAlmostEqual(stats["F"][1], 1 / 6)
        self.assertEqual(stats["F"][2], [2000, 1000, 3500])
        self.assertEqual((flips[-1], flips[1], faster), (1, 1, 4))

    def test_reject_wrong_or_unpaired_observation(self):
        for field, value in (("table", "24"), ("replays", "126"), ("input_sha256", "other"),
                             ("page", "other"), ("slot", "3"), ("task", "squad"), ("phase", "warmup"),
                             ("wall_s", "nan"), ("wall_s", "2.4"), ("correct", "2")):
            with self.subTest(field=field, value=value):
                rows = requests()
                self.assertEqual(rows[2]["arm"], "F")
                rows[2][field] = value
                with self.assertRaises(ValueError):
                    review.compare(rows, self.sizes)
        for rows in (requests()[:-1], requests() + requests()[:1]):
            with self.assertRaises(ValueError):
                review.compare(rows, self.sizes)

    def test_reject_wrong_device_or_binary(self):
        lock = dict(sampling=review.TASKS, manifest="panel", timeline=dict(A=[], B=[], EF=[]),
                    binaries={"binary": "verified"})
        raw = json.dumps(lock).encode()
        record = dict(same_physical_device=True, runs={})
        for arms, engine in (("A", "bf16"), ("B", "w8a8"), ("EF", "portable")):
            cfg = dict(arms=arms, engine=engine, panel="unseen", dataset="panel", timeline=[], pages=True,
                       drivers={"lock.json": hashlib.sha256(raw).hexdigest()})
            record["runs"]["fresh" + arms] = dict(config=cfg, n=sum(review.TASKS.values()) * len(arms),
                                                  graph="FULL_DECODE_ONLY", vllm="0.20.0",
                                                  audited_layers=48, binaries=lock["binaries"])
        review.verify_runs(record, raw, lock["binaries"])
        with self.assertRaisesRegex(ValueError, "physical device"):
            review.verify_runs(dict(record, same_physical_device=False), raw, lock["binaries"])
        with self.assertRaisesRegex(ValueError, "binaries"):
            review.verify_runs(record, raw, {"binary": "old"})
