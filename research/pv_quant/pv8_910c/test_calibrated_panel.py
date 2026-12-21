"""Adversarial edits to synthetic four-way calibration measurements."""

import copy
import unittest

import calibrated_audit as audit
import calibrated_panel as run


class CalibrationComparison(unittest.TestCase):
    def test_orders(self):
        orders = run.ORDERS
        for a in zip(*orders, strict=True):
            self.assertEqual(set(a), set(run.ARMS))
        pairs = [(a,b) for row in orders for a,b in zip(row[:-1], row[1:], strict=True)]
        self.assertEqual(len(set(pairs)), 12)

    def test_runtime_fragments(self):
        compile("class W:\n" + run.both_live.METHOD + run.TOGGLE, "worker", "exec")
        compile("def run():\n" + run.SETUP + "    if not rounds:\n" + run.TASK, "loop", "exec")
        self.assertIn("case[\"reference_table\"]=use_table(\"dev_pv\")", run.TASK)
        self.assertIn("for forward in (False,True)", run.TASK)
        self.assertIn('assert len(got)==OUTPUT_TOKENS==128', run.TASK)

    def test_decode_fallback_mapping(self):
        # decode_host_compat.status returns a mapping of reasons to counts.
        assertion = next(s.strip() for s in run.TASK.splitlines() if "graph_fallbacks" in s)
        def check(previous, current):
            exec(assertion, dict(prev={"graph_fallbacks":previous}, now={"graph_fallbacks":current}))
        check({}, {})
        for prev, now in [({}, {"fallback":1}), ({"fallback":1}, {"fallback":1}), (0, 0), ({}, 0)]:
            with self.assertRaises(AssertionError):
                check(prev, now)

    def test_original_and_consumed_length(self):
        item = dict(id="id", index=0, input_sha="f" * 64, kind="text",
                    length_bin="long", difficulty="hard", tokens=93018)
        audit.check_input(item, dict(item), "long", 0)
        with self.assertRaises(AssertionError):
            audit.check_input(item, dict(item), "short", 0)
        with self.assertRaises(AssertionError):
            audit.check_input(item, dict(item, input_sha="0" * 64), "long", 0)
        item["tokens"] = 32768
        audit.check_input(item, dict(item), "short", 0)
        item["tokens"] = 32767
        with self.assertRaises(AssertionError):
            audit.check_input(item, dict(item), "long", 0)

    def test_direction(self):
        data = {"guard_proofs": [], "audit": [list(k)+[1e-6,1.,.001,.002,0,0] for k in audit.TRACKED]}
        orig = audit.extract_counts(data)
        self.assertEqual(audit.error_stats([orig])["n"], 288)
        self.assertEqual(audit.error_stats([orig])["above"], 0)
        peak = copy.deepcopy(orig)
        peak[4][:2] = [0.0001, 1.]
        comp = audit.join([audit.error_stats([orig]), audit.error_stats([peak])])
        self.assertEqual(comp["above"], 1)
        self.assertEqual(comp["peak"][1], 1)
        with self.assertRaises(AssertionError):
            audit.extract_counts(dict(data,audit=data["audit"][:-1]))
        with self.assertRaises(AssertionError):
            audit.extract_counts(dict(data,audit=data["audit"][:-1]+[data["audit"][0]]))
        data["audit"][1][-1] = 1
        with self.assertRaises(AssertionError):
            audit.extract_counts(data)
        data["guard_proofs"] = [list(audit.TRACKED[1]) + [
            {"method":"forced_union_v1", "both_match":True, "halves":[0]}
        ]]
        self.assertEqual(audit.error_stats([audit.extract_counts(data)])["flags"], 1)

    def test_speed_and_quality(self):
        rows = []
        for i in range(4):
            times = {a: [10. - j, 7., 19. - j] for j, a in enumerate(run.ARMS)}
            scores = {a:[int(j == 3), int(j == 3), 3] for j,a in enumerate(run.ARMS)}
            scores.update(bf16=[0,0,1],native=[0,0,1])
            rows.append(dict(cluster=str(i//2), times=times, scores=scores))
        q = audit.scoring(rows)
        self.assertEqual(q["groups"], 2)
        self.assertEqual(q["contrasts"]["dev_pv-native"]["won"], 4)
        self.assertEqual(q["contrasts"]["dev_pv-native"]["gain_pp"][0], 100)
        t = audit.paired_times([r["times"] for r in rows])
        paired = t["paired"]["stock_c8-dev_pv"]
        self.assertEqual(paired["saved"], [3.,0.,3.])
        self.assertEqual(paired["faster"], [4,0,4])
        self.assertAlmostEqual(paired["speed"][0], 10/7)
