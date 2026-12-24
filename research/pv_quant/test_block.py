"""CPU-only regressions for the shared-scale T150 experiment."""

import json
import unittest
from pathlib import Path
from statistics import mean, median

if __package__:
    from .pv_policy import CONTEXTS, resolve
else:
    from pv_policy import CONTEXTS, resolve


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(
            Path(__file__).with_name("block_results.json").read_text(encoding="utf-8")
        )

    def test_plans(self):
        for t, orig in (("block127", "dyn127"), ("block255", "select")):
            active = set()
            for n, count in zip(CONTEXTS, (0, 42, 47, 47)):
                group = set()
                for l in range(48):
                    plan = resolve(t, l, n)
                    self.assertEqual(plan, resolve(orig, l, n))
                    if plan != "fast":
                        group.add(l)
                self.assertEqual(len(group), count)
                active.update(group)
            self.assertEqual(active, set(range(48)) - {45})

    def test_evidence(self):
        r = self.r
        self.assertEqual(len(r["checks"]), 40)
        for t in r["checks"]:
            self.assertTrue(0 <= t["contract"] < 0.01 and 0 <= t["decode_l2"] < 0.01)
        for n, count in zip(CONTEXTS[1:], (168, 188, 188)):
            self.assertEqual(r["screen"][str(n)]["groups"], count)
        self.assertEqual(len(r["bench"]), 4)
        for t in r["bench"]:
            k = t["kernels"]
            self.assertEqual(
                k["full_block127"]["sections"], k["full_center127"]["sections"]
            )
            for v in k.values():
                self.assertEqual(len(v["timed_hash"]), 64)

    def test_medians(self):
        t, p = self.r["timing"], self.r["profile"]
        self.assertEqual(t["trajectory"], p["trajectory"])
        for a, rows in t["rows"].items():
            self.assertEqual(len(rows), 10)
            self.assertEqual([median(x) for x in zip(*rows)], t["medians"][a])
            observations = p["ms_per_rank_request"][a]
            self.assertEqual(len(observations), 6)
            for k, x in p["mean_ms"][a].items():
                self.assertAlmostEqual(x, mean(s[k] for s in observations))
        for rows in self.r["outer"].values():
            self.assertEqual(len(rows), 6)
            for x in rows:
                self.assertAlmostEqual(
                    mean(x["by_rank"]) + x["rest_ms"], x["decode_ms"]
                )

    def test_counts(self):
        self.assertEqual(set(self.r["cases"]), set(self.r["timing"]["rows"]) | {"w8a8"})
        for a, rows in self.r["cases"].items():
            self.assertEqual(len(rows), 64)
            self.assertEqual(list(map(sum, zip(*rows))), self.r["totals"][a])
            for h, exact, u in rows:
                self.assertTrue(0 <= h <= u <= 8 and exact in (0, 1))
                if exact:
                    self.assertEqual(h, 8)


if __name__ == "__main__":
    unittest.main()
