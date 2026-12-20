"""Offline regression checks for depth selection, graph identity and separate gate failures."""

from __future__ import annotations

import itertools
import unittest
from copy import deepcopy

from mixed_depth import depth, plan

import gate_audit
import policy_audit as audit


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rules = plan()
        self.timing = audit.read(audit.TARGET)
        self.gates = audit.read(gate_audit.TARGET)

    def test_selection_when_rotating_alternatives(self):
        ids = self.timing["kernels"]
        for context, count in ((16384, 0), (24576, 9), (32768, 15)):
            self.assertEqual(
                sum(depth(i, context, self.rules) == 6 for i in range(48)), count
            )
            for layer in range(48):
                if context == 16384:
                    for name in ("int8", "int8-three", "int8-six"):
                        self.assertEqual(
                            audit.identity(name, layer, context, ids, self.rules),
                            ids["pv8_16"],
                        )
                else:
                    self.assertEqual(
                        audit.identity("int8-six", layer, context, ids, self.rules),
                        ids["pv8_32"],
                    )
                    self.assertEqual(
                        audit.identity("int8-three", layer, context, ids, self.rules),
                        ids["three"],
                    )
                    mixed_id = audit.identity("int8", layer, context, ids, self.rules)
                    self.assertEqual(
                        mixed_id,
                        ids[
                            "pv8_32"
                            if depth(layer, context, self.rules) == 6
                            else "three"
                        ],
                    )

    def test_complete_trace_rejects_a_wrong_binary_in_one_layer(self):
        ids = self.timing["kernels"]
        mode = "int8"

        def actual(i, c):
            return audit.identity(mode, i, c, ids, self.rules)

        view = [
            {
                "rank": r,
                "context_calls": {str(c): 48 for c in audit.LENGTHS},
                "expanded_layers": 0,
                "last_binaries": {str(c): actual(47, c) for c in audit.LENGTHS},
            }
            for r in (0, 1)
        ]
        workers = [
            {
                "rank": r,
                "mode": mode,
                "hits": [[i, c, actual(i, c)] for i, c in sorted(audit.ALL)],
            }
            for r in (0, 1)
        ]
        audit.trace(mode, view, workers, ids, self.rules)
        bad = deepcopy(workers)
        next(row for row in bad[1]["hits"] if row[:2] == [36, 32768])[2] = ids["three"]
        with self.assertRaises(AssertionError):
            audit.trace(mode, view, bad, ids, self.rules)
        workers[0]["hits"][0] = workers[0]["hits"][-1]
        with self.assertRaises(AssertionError):
            audit.trace(mode, view, workers, ids, self.rules)

    def test_order_and_times(self):
        self.assertEqual(
            len({(a, b) for row in audit.ORDERS for a, b in itertools.pairwise(row)}),
            12,
        )
        for position in range(4):
            self.assertEqual({t[position] for t in audit.ORDERS}, set(audit.LABELS))
        for change in ("overlap", "order", "wall", "gate"):
            value = deepcopy(self.timing)
            if change == "overlap":
                value["ordered_logs"][1] = value["ordered_logs"][0]
            elif change == "order":
                value["samples"][0] = value["samples"][1]
            elif change == "wall":
                value["samples"][1]["mixed"][-1] = 1.0
            else:
                value["gates"]["c8"]["checks"] = 0.01
            with self.subTest(change=change), self.assertRaises(AssertionError):
                audit.verify(value)

    def test_failed_precheck_is_not_a_measured_trial(self):
        gate_audit.review(self.gates, self.timing)
        failed = self.gates["interrupted"]
        failed["samples"] = 1
        with self.assertRaises(AssertionError):
            gate_audit.review(self.gates, self.timing)
        failed["samples"] = 0
        self.gates["completed"]["trace"][0]["total_error"] *= 2.0
        with self.assertRaises(AssertionError):
            gate_audit.review(self.gates, self.timing)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    unittest.main()
