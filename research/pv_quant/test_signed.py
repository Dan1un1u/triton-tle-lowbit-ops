"""Check the static-V rounding experiment without a GPU."""

import json
import unittest
from pathlib import Path
from statistics import median

if __package__:
    from .pv_policy import CONTEXTS, PLANS, resolve
else:
    from pv_policy import CONTEXTS, PLANS, resolve


class SignedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(
            Path(__file__).with_name("signed_results.json").read_text(encoding="utf-8")
        )

    def test_protected_windows(self):
        for n in CONTEXTS:
            for layer in range(48):
                original = resolve("select", layer, n)
                for trial in ("direct127", "center127"):
                    candidate = resolve(trial, layer, n)
                    if original == "fast":
                        self.assertEqual(candidate, "fast")
                    else:
                        self.assertEqual(
                            PLANS[candidate],
                            PLANS[original]._replace(phase=0, debias=False),
                        )

    def test_graph(self):
        timing = self.r["timing"]
        self.assertEqual(len(timing["rows"]), 5)
        for arm, rows in timing["rows"].items():
            self.assertEqual(len(rows), 10)
            self.assertEqual(timing["medians"][arm], [median(v) for v in zip(*rows)])
        self.assertEqual(len(self.r["bench"]), 4)
        for row in self.r["bench"]:
            for suffix in ("", "127"):
                self.assertEqual(
                    row["kernels"]["full_direct" + suffix],
                    row["kernels"]["full_center" + suffix],
                )
            for obj in row["kernels"].values():
                self.assertEqual(set(obj["sections"]), {".text", ".rodata"})
                self.assertEqual(len(obj["timed_hash"]), 64)

    def test_values(self):
        self.assertEqual(len(self.r["checks"]), 40)
        for t in self.r["checks"]:
            self.assertTrue(0 <= t["contract"] < 0.01 and 0 <= t["decode_l2"] < 0.01)
            self.assertEqual(
                t["center_nonzero"] > 0, t["arm"].startswith("full_center")
            )
        for n, count in zip(CONTEXTS[1:], (168, 188, 188)):
            g = self.r["screen"]["pooled"][str(n)]
            self.assertEqual(g["groups"], count)
            for key in "CFEX":
                self.assertAlmostEqual(
                    g["percent"][key][2], g["percent"]["B"][2], places=5
                )

    def test_natural(self):
        self.assertEqual(len(self.r["cases"]), 6)
        for a, rows in self.r["cases"].items():
            self.assertEqual(len(rows), 64)
            self.assertEqual(self.r["totals"][a], list(map(sum, zip(*rows))))
            for hits, exact, anywhere in rows:
                self.assertTrue(0 <= hits <= anywhere <= 8 and exact in (0, 1))
                if exact:
                    self.assertEqual(hits, 8)


if __name__ == "__main__":
    unittest.main()
