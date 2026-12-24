"""CPU-only consistency checks for the published transfer measurements."""

import json
import unittest
from pathlib import Path
from statistics import median

if __package__:
    from .pv_policy import CONTEXTS, POLICY
else:
    from pv_policy import CONTEXTS, POLICY


class KVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(
            Path(__file__).with_name("kv_results.json").read_text(encoding="utf-8")
        )

    def test_dispatch(self):
        for tag in ("ak", "av", "akv"):
            self.assertEqual(POLICY[tag], POLICY["select"])
        self.assertEqual(len(CONTEXTS), 4)

    def test_matched(self):
        for group in self.data["screen"].values():
            self.assertEqual(set(group), {"benchmark", "articles"})
            for n in ("16384", "24576", "32768"):
                a, b = (group[name][n] for name in ("benchmark", "articles"))
                for key in ("dynamic", "ascend_K", "ascend_V", "ascend_KV"):
                    self.assertAlmostEqual(
                        a["percent"][key], b["percent"][key], places=5
                    )
                for mat in a["head_distance"].values():
                    self.assertEqual(
                        [row.index(min(row)) for row in mat], list(range(4))
                    )

    def test_replay(self):
        for key, count in (("contract", 6), ("decode_l2", 8)):
            rows = [r for r in self.data["checks"] if key in r]
            self.assertEqual(len(rows), count)
            self.assertTrue(all(0 <= r[key] < 0.01 for r in rows))
            self.assertEqual({r["rank"] for r in rows}, {0, 1})

    def test_retrieval(self):
        self.assertEqual(
            self.data["prefill"]["request_set"], self.data["both"]["request_set"]
        )
        for session in ("prefill", "both", "vonly"):
            rec = self.data[session]
            self.assertEqual(rec["both"], session != "prefill")
            self.assertEqual(rec["request_set"], self.data["both"]["request_set"])
            for name, rows in rec["samples"].items():
                self.assertEqual(len(rows), 24)
                self.assertEqual(
                    rec["totals"][name], [sum(v) for v in zip(*rows.values())]
                )
                for hits, exact, unordered in rows.values():
                    self.assertTrue(0 <= hits <= unordered <= 8 and exact in (0, 1))

    def test_latency(self):
        for group in ("timing", "timing_v"):
            self.check_latency(self.data[group])

    def check_latency(self, timing):
        for arm, rows in timing["rows"].items():
            self.assertEqual(len(rows), 4)
            for i, field in enumerate(("prefill_s", "decode_s", "wall_s")):
                self.assertAlmostEqual(
                    median(x[i] for x in rows.values()), timing["medians"][arm][field]
                )


if __name__ == "__main__":
    unittest.main()
