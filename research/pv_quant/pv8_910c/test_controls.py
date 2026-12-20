"""Small adversarial fixtures for the independent control experiments."""

import copy
import unittest

import numpy as np

import record_repeat as repeat
import score_audit as score
import value_model_audit as value


def example():
    zero = [0, 0, 2, [1.0, 1.1, 2.2]]
    one = [1, 1, 2, [1.0, 1.1, 2.2]]
    rows = []
    for q in range(12):
        # Deliberately unequal sizes within SQuAD (one and five);
        # Hotpot contains six independent questions.
        squad = q < 6
        cluster = str(int(q > 0) if squad else q)
        err = dict(n=288, d2=1e-6, n2=1, over=0, worst=0.003)
        r = dict(item=str(q), cluster=cluster, domain="squad" if squad else "hotpot")
        r.update({k: zero for k in set(score.ARMS) | set(value.ARMS)})
        r.update(bf16=one, pv_errors=err, dev_pv_errors=err)
        r.update(mixed=one if squad else zero, dev_mixed=one if squad else zero)
        r.update(wide=one if squad else zero)
        rows.append(r)
    return rows


class TestControls(unittest.TestCase):
    def test_equal_sources_even_with_unequal_article_sizes(self):
        rows = example()
        estimates = value.paired(rows)
        result = estimates["c8-to-mixed"]
        for key in ("delta_pp", "high", "low"):
            np.testing.assert_allclose(result[key], [50, 50])
        self.assertTrue(result["paired_in_engine"])
        self.assertFalse(estimates["mixed-to-dev_mixed"]["paired_in_engine"])
        stats = score.summary(rows)["delta"]["wide-c8"]
        np.testing.assert_allclose(stats["paired95"], [[0.5, 0.5]] * 2)
        self.assertEqual((stats["gained"], stats["lost"]), (6, 0))

    def test_cannot_silently_lose_one_source(self):
        with self.assertRaises(AssertionError):
            value.paired(example()[1:])

    def test_calibration_archive_validation(self):
        rows = example()
        result = value.analyze(rows)
        self.assertAlmostEqual(result["pv_errors"]["relative"], 0.001)
        self.assertEqual(result["dev_pv_errors"]["n"], 288 * 12)
        for change in [dict(over=1), dict(n=287), dict(worst=0.0001), dict(n2=float("inf"))]:
            changed = copy.deepcopy(rows)
            changed[0]["pv_errors"].update(change)
            with self.assertRaises(AssertionError):
                value.analyze(changed)
        with self.assertRaises(AssertionError):
            value.analyze(rows + rows[:1])

    def test_repeat_counts_queries_not_fields_or_rounds(self):
        good = [True, [1] * 8, 8, 8, 16]
        miss = [False, [0] * 8, 0, 0, 0]
        rows = [
            {"unchanged": [True, False], "scores": [[good, miss], [good, good]]},
            {"unchanged": [False, True], "scores": [[good, good], [miss, good]]},
        ]
        result = repeat.analyze(rows)
        self.assertEqual(result["size"], 2)
        self.assertEqual(result["same_answer"], [1, 1])
        self.assertEqual(result["ordered"]["counts"], [[16, 8], [8, 16]])
        self.assertEqual(result["exact"]["repeat_changed"], [1, 1])
        self.assertEqual(result["exact"]["delta"], 0.0)
        self.assertEqual(result["exact"]["95"], [-0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
