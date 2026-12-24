"""CPU checks for the direct-V trial and its sanitized server evidence."""

import json
import unittest
from pathlib import Path
from statistics import median

if __package__:
    from .pv_policy import CONTEXTS, POLICY
else:
    from pv_policy import CONTEXTS, POLICY


class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(
            Path(__file__).with_name("direct_results.json").read_text(encoding="utf-8")
        )

    def test_rounding(self):
        # Every possible prefix code sum including signed halfway cases.
        for s in range(-127 * 8192, 127 * 8192 + 1):
            a = 15 * s
            if ((a + 65535 + ((a >> 17) & 1)) >> 17) != round(a / 131072):
                self.fail(f"bad center for sum {s}")

    def test_causal_window(self):
        self.assertEqual(CONTEXTS[0], 8192)
        for arm in ("direct", "center"):
            self.assertEqual(POLICY[arm], POLICY["select"])
            self.assertEqual(set(POLICY[arm][0]), {"fast"})

    def test_checks(self):
        for name in ("check1", "check2"):
            rows = self.r[name]
            for arm in ("full_select", "full_direct", "full_center"):
                group = [x for x in rows if x["arm"] == arm]
                self.assertEqual({x["layer"] for x in group}, {16, 24, 36, 47})
                self.assertEqual({x["rank"] for x in group}, {0, 1})
                for x in group:
                    self.assertTrue(
                        0 <= x["contract"] < 0.01 and 0 <= x["decode_l2"] < 0.01
                    )
                    self.assertEqual(x["center_nonzero"] > 0, arm == "full_center")

    def test_cases(self):
        a, b = self.r["hold7"], self.r["hold8"]
        self.assertEqual((a["start"], b["start"]), (216, 248))
        self.assertNotEqual(a["inputs"], b["inputs"])
        self.assertEqual(
            set(self.r["totals"]),
            {"w8a8", "frozen", "full_select", "full_direct", "full_center"},
        )
        for name, sums in self.r["totals"].items():
            rows = a["rows"][name] + b["rows"][name]
            self.assertEqual(len(rows), 64)
            self.assertEqual(sums, [sum(x) for x in zip(*rows)])
            for hits, exact, unordered in rows:
                self.assertTrue(0 <= hits <= unordered <= 8 and exact in (0, 1))
                if exact:
                    self.assertEqual(hits, 8)

    def test_native_repeat(self):
        for k in ("hold7", "hold8"):
            trial = self.r["first_native"][k]
            self.assertEqual(len(trial["rows"]), 32)
            self.assertTrue(0 <= trial["same_output"] <= 32)
            self.assertTrue(0 <= trial["same_ordered_flags"] <= 32)

    def test_medians(self):
        self.assertEqual(self.r["timing"]["trajectory"], self.r["repeat"]["trajectory"])
        for name in ("timing", "repeat"):
            for arm, rows in self.r[name]["rows"].items():
                self.assertEqual(len(rows), 8)
                self.assertEqual(
                    self.r[name]["medians"][arm], [median(x) for x in zip(*rows)]
                )
        for row in self.r["writer"]:
            for arm, samples in row["samples"].items():
                self.assertEqual(len(samples), 32)
                self.assertAlmostEqual(row["ms"][arm], median(samples))

    def test_residual(self):
        for n, count in zip(CONTEXTS[1:], (168, 188, 188)):
            grp = self.r["screen"]["pooled"][str(n)]
            self.assertEqual(grp["groups"], count)
            for arm in "CUH":
                self.assertAlmostEqual(
                    grp["percent"][arm][2], grp["percent"]["B"][2], places=5
                )


if __name__ == "__main__":
    unittest.main()
