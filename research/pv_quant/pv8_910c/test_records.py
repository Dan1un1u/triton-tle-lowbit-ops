"""Local controls for the 32K table probes. No tokenizer or accelerator needed."""

import math
import unittest
from copy import deepcopy

import record_audit as audit
from record_score import benchmark_score
from record_inputs import format_stress


class Tokens:
    def __init__(self, text):
        self.text = text

    def token_to_id(self, token):
        assert token == "<|im_end|>"
        return 42

    def decode(self, ids, skip_special_tokens):
        assert ids == [1, 2] and skip_special_tokens
        return self.text


class Tests(unittest.TestCase):
    gold = [str(n) for n in range(100001, 100009)]

    def verdict(self, values, table=True):
        text = ", ".join(values)
        return benchmark_score(Tokens(text), [1, 2, 42, 55] + [0] * 124, self.gold if table else [])

    def test_full_and_extra(self):
        for values, correct in [(self.gold, True), (self.gold + ["777777"], False)]:
            a = self.verdict(values)
            self.assertIs(a["correct"], correct)
            self.assertEqual(a["field_mask"], [1] * 8)
            self.assertEqual(audit.score(dict(a, replays=[127, 127]), True)[2], 8)

    def test_order(self):
        a = self.verdict(self.gold[::-1])
        self.assertFalse(a["correct"])
        self.assertEqual(a["field_mask"], [0] * 8)
        self.assertEqual(a["recovered"], 8)
        b = self.verdict(["1000011", "01111000002"])
        self.assertEqual(b["numbers"], 0)

    def test_ledger_no_score(self):
        a = self.verdict([], False)
        self.assertIsNone(audit.score(dict(a, replays=[127, 127]), False))
        self.assertNotIn("field_mask", a)
        specs = [format_stress.spec(i) for i in range(96)]
        self.assertEqual(len(set(specs)), 96)
        self.assertEqual(len(set(i for i, _ in specs)), 12)

    def test_no_partial_coverage_and_count_violation(self):
        item = "ledger-000"
        layer = dict(item=item, flags=0, guard_proof="", rejects=0, sq_error=1., sq_norm=10000.,
                     l2=0.01, p99=0.02)
        rows = [dict(layer, rank=r, layer=l, context=c, pages=(3 if c == 16384 else 6))
                for r, l, c in audit.qa.KEYS]
        out = audit.fw.new()
        audit.numeric([out], item, iter(rows), None)
        self.assertEqual(out["over"], 288)
        self.assertEqual(out["fail"], {item})
        self.assertTrue(math.isclose(math.sqrt(out["error"] / out["norm"]), .01))
        bad = deepcopy(rows)
        bad[-1] = bad[0]
        with self.assertRaises(KeyError):
            audit.numeric([audit.fw.new()], item, iter(bad), None)
        with self.assertRaises(AssertionError):
            bad = deepcopy(rows)
            bad[0]["flags"] = 1
            audit.numeric([audit.fw.new()], item, iter(bad), None)


if __name__ == "__main__":
    unittest.main()
