"""Negative checks for the frozen-decode prefill isolation protocol."""

import copy
import unittest

import isolation_audit as a


def sample():
    case = {"order": a.iso.ORDERS[0]}
    for k in a.iso.ARMS:
        points = (
            [[layer, ctx, 0.0002] for layer in (0, 2, 47) for ctx in (16384, 24576, 32768)]
            if k != "c8"
            else []
        )
        case[k] = {
            "replays": [127, 127],
            "paths": [
                {
                    "rank": r,
                    "arm": k,
                    "proofs": points,
                    "rows": 192,
                    "output_changes": 0 if k == "c8" else 144,
                }
                for r in (0, 1)
            ],
        }
    return case


class VerifyIsolation(unittest.TestCase):
    def test_trace_coverage(self):
        case = sample()
        self.assertEqual(len(a.trace(case, 0)), 54)
        for k, new in [
            ("rows", 191),
            ("output_changes", 120),
            ("rank", 1),
            ("arm", "c8"),
            ("proofs", []),
        ]:
            row = copy.deepcopy(case)
            row["kv"]["paths"][0][k] = new
            with self.assertRaises(AssertionError):
                a.trace(row, 0)
        row = copy.deepcopy(case)
        row["bf"]["paths"][1]["proofs"][-1][-1] = 0.01
        with self.assertRaises(AssertionError):
            a.trace(row, 0)
        case["c8"]["replays"] = [126, 127]
        with self.assertRaises(AssertionError):
            a.trace(case, 0)

    def test_schedule(self):
        o = a.iso.ORDERS
        for col in zip(*o, strict=True):
            self.assertEqual(set(col), set(a.iso.ARMS))
        self.assertEqual(len({p for r in o for p in zip(r, r[1:], strict=False)}), 12)
        for s in (
            a.iso.PROBE,
            "class Runner:\n" + a.iso.SETTING,
            "def task():\n    if True:\n" + a.iso.TASKS,
        ):
            compile(s, "isolation", "exec")

    def test_matched_differences(self):
        rows = [{k: [1, 1, 2] for k in a.ARMS} for _ in range(4)]
        for j, x in enumerate(rows):
            x.update(cluster=str(j // 2), c8=[0, 0, 1])
        result = a.stats(rows)
        self.assertEqual(result["articles"], 2)
        self.assertEqual(result["contrasts"]["bf-c8"]["interval"], [[100, 100], [100, 100]])
        self.assertEqual(result["contrasts"]["c8-kv"]["lost"], 4)
        self.assertEqual(result["contrasts"]["k-bf"]["new"], 0)
        self.assertEqual(result["contrasts"]["bf-native"]["delta_pp"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
