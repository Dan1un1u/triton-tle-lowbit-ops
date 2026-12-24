"""CPU-only replay and routing invariants for the T150 transfer study."""

import json
import struct
import unittest
from collections import Counter
from pathlib import Path
from statistics import median

if __package__:
    from .pv_policy import CONTEXTS, PLANS, resolve
else:
    from pv_policy import CONTEXTS, PLANS, resolve


class TransferTests(unittest.TestCase):
    def test_signed_round_even(self):
        for u in range(127 * 256 + 1):
            value = u / 256
            low = struct.pack("<f", 12582912 + value)[0]
            self.assertEqual(low, round(value))
            self.assertLess(low, 128)

    def test_frozen_window(self):
        for name, counts in [("dyn127", [0, 42, 47, 47]), ("mix127", [0, 30, 40, 43])]:
            for n, count in zip(CONTEXTS, counts):
                hit = 0
                for layer in range(48):
                    a = resolve("select", layer, n)
                    b = resolve(name, layer, n)
                    if a == "fast" or a == b:
                        self.assertEqual(a, b)
                        continue
                    self.assertEqual(PLANS[a]._replace(phase=0, debias=False), PLANS[b])
                    hit += 1
                self.assertEqual(hit, count)

    def test_archive(self):
        path = Path(__file__).with_name("transfer_results.json")
        d = json.loads(path.read_text(encoding="utf-8"))
        for context, layers in d["screen"]["routes"].items():
            self.assertEqual(
                layers,
                [
                    i
                    for i in range(48)
                    if resolve("mix127", i, int(context)).startswith("s127")
                ],
            )
        self.assertEqual(d["screen"]["policy"], "A" * 48)
        for name, err in d["core"]["contract"].items():
            self.assertGreater(err, 0, name)
            self.assertLess(err, 0.01, name)
        self.assertEqual(len(d["model"]), 4)
        self.assertEqual([r["kind"] for r in d["model"]].count("recall"), 1)
        for boundary in d["boundary"]:
            for m in boundary["metrics"].values():
                if "impl" in m:
                    self.assertLess(m["impl"], 0.01)
        for run in d["model"]:
            if "full_mix127" in run["hits"]:
                self.assertEqual(run["order"], "williams4")
                self.assertEqual({len(rows) for rows in run["rows"].values()}, {8})
            for arm, hits in run["hits"].items():
                if arm.startswith("full_"):
                    expected = Counter(
                        f"{resolve(arm[5:], l, n)}_{n}"
                        for n in CONTEXTS
                        for l in range(48)
                    )
                    self.assertEqual(expected, hits)
                rows = run["rows"][arm]
                if run["kind"] == "model":
                    for i, key in enumerate(("prefill_s", "decode_s", "wall_s")):
                        self.assertAlmostEqual(
                            median(row[i] for row in rows), run["medians"][arm][key]
                        )
                else:
                    self.assertEqual(sorted(row[0] for row in rows), list(range(24)))
                    self.assertTrue(
                        all(0 <= r[1] <= 8 and r[2] in (0, 1) for r in rows)
                    )


if __name__ == "__main__":
    unittest.main()
