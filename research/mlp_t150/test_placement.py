"""CPU invariants for Gate traffic and the diagnostic pipeline. No device needed."""

import unittest
from placement_cost import demand, request, select, replay, EXPERT, ROW, bytes_for
from placement_study import validate, counterfactual
from gate_ownership import top, wide_tails


def synthetic(a, b, hot):
    record = [a, [], [], []]
    prefix = 0
    for i, (x, y) in enumerate(zip(a, b)):
        p, q = wide_tails(x, y, "wide4") if i in hot else (x, y)
        record[1].append(x - p)
        record[2].append(q)
        prefix += (x + q + 255) // 256 + (x - p + 255) // 256
        record[3].append(prefix)
    return record


class PlacementTests(unittest.TestCase):
    def test_weight_crossover(self):
        self.assertEqual(ROW * 2052, EXPERT)
        self.assertEqual(demand(128, 128), (0, 0))
        self.assertEqual(demand(256, 256), (256, 256))
        self.assertEqual(demand(385, 0), (385, 0))

    def test_accounting(self):
        a = [4096] * 8 + [0] * 120
        b = [256] * 128
        a[0] -= 1
        a[10] += 1
        b[12] += 128
        b[10] -= 128
        for n in (0, 48, 64, 80, 96, 128):
            selected = top([x + y for x, y in zip(a, b)], n)
            x, y = synthetic(a, b, selected), synthetic(b, a, selected)
            validate(x, y, selected)
            y[3][0] += 1
            with self.assertRaises(AssertionError):
                validate(x, y, selected)
            ref = counterfactual(a, b, selected)
            loads, vectors, counts = request([a] * 192, [b] * 192)
            keep = select(counts, n, False)
            z = bytes_for(loads, keep, 0)
            self.assertEqual(len(keep), 48 * n)
            self.assertEqual(z["rows"], 192 * ref["remote"])
            self.assertEqual(z["peak"], 192 * ref["peak_send"])
            self.assertEqual(
                sum(vectors) + z["rows"],
                2 * 192 * 32768
                + sum(v for i, v in enumerate(vectors) if i not in keep),
            )

    def test_selection_uses_previous_input(self):
        x = [4096] * 8 + [0] * 120
        y = list(reversed(x))
        first = request([x] * 192, [x] * 192)
        second = request([y] * 192, [y] * 192)
        z = replay([second, second], first, 8)
        self.assertEqual(z["oracle_each_no_copy"]["mean_both_tx_mib"], 0)
        one = z["causal_decay0_horizon0"]
        self.assertEqual(one["mean_arrivals"], 48 * 8 / 2)
        self.assertEqual(
            one["mean_both_activations_mib"],
            z["fixed"]["mean_both_activations_mib"] / 2,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    unittest.main()
