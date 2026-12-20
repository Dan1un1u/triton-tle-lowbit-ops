"""Negative tests for repair-only comparisons. These do not need a device."""

import copy
import unittest

from repair_live import ARMS, ORDERS
from repair_model_audit import LENGTHS, check_item


def example():
    settings = {"span": 1, "indices": [23], "reps": 1}
    sample = {"order": ORDERS[0]}
    checks = []
    for rank in range(2):
        matches = []
        for ctx in LENGTHS:
            for mode in ("pv16", "f16") if ctx == 16384 else ("pv3", "s8"):
                matches.append([ctx, mode, 1, [6, 7] if rank else []])
        checks.append({"rank": rank, "tensors": 144, "worst": 0.005, "match": matches})
    for name in ARMS:
        low = name.startswith("mixed")
        narrow = name.endswith("_narrow")
        pre = 1700 - 100 * low - 25 * narrow
        paths = []
        for rank in range(2):
            entries = checks[rank]["match"][0 if low else 1 :: 2]
            fix = [row[:3] for row in entries] if narrow else []
            paths.append([rank, 144 if low else 0, fix])
        sample[name] = {
            "replays": [127, 127],
            "trace": paths,
            "generated": "1" * 64,
            "elapsed": [pre, 1050, pre + 1052],
        }
    return settings, {"index": 23, "request": "0" * 64, "checks": checks, "samples": [sample]}


class RecoveryTest(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(len({p for row in ORDERS for p in zip(row, row[1:], strict=False)}), 12)
        self.assertTrue(all(set(col) == set(ARMS) for col in zip(*ORDERS, strict=False)))
        r, x = example()
        outcome = check_item(x, r, 0)
        self.assertEqual(outcome["counts"], [6, 6])
        self.assertEqual(outcome["prefill_saved_wins"]["c8_narrow-mixed_narrow"], [100, 1])
        self.assertEqual(outcome["prefill_saved_wins"]["mixed-mixed_narrow"], [25, 1])

    def test_never_silently_use_wrong_timing(self):
        r, x = example()
        for fn in (
            lambda s: s["c8"]["trace"][0][2].append([16384, "f16", 1]),
            lambda s: s["mixed"]["trace"][1].__setitem__(1, 143),
            lambda s: s["mixed_narrow"]["replays"].pop(),
            lambda s: s["mixed_narrow"]["trace"][0][2][0].__setitem__(1, "pv3"),
            lambda s: s["c8_narrow"]["trace"][1][2][0].__setitem__(2, 32),
            lambda s: s["c8"]["elapsed"].__setitem__(0, float("nan")),
            lambda s: s.__setitem__("order", ORDERS[2]),
        ):
            y = copy.deepcopy(x)
            fn(y["samples"][0])
            with self.assertRaises(AssertionError):
                check_item(y, r, 0)

    def test_guard(self):
        r, x = example()
        for fn in (
            lambda row: row["match"].pop(),
            lambda row: row.__setitem__("worst", 0.01),
            lambda row: row["match"][0][3].append(7),
            lambda row: row["match"][1][3].append(1024),
            lambda row: row.__setitem__("rank", 0),
        ):
            y = copy.deepcopy(x)
            fn(y["checks"][1])
            with self.assertRaises(AssertionError):
                check_item(y, r, 0)


if __name__ == "__main__":
    unittest.main()
