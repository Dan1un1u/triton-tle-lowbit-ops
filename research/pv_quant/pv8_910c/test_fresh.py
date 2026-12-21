"""Prospective question split, adapter identity and independent contrasts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import fresh_audit as audit
import fresh_inputs as prepare
import stage_fresh as stage


class NewQuestions(unittest.TestCase):
    def test_identity_domain_and_counts(self):
        spec = audit.manifest(audit.ROOT / "manifest.json")
        a, b = (spec["selection"][k] for k in audit.SETS)
        self.assertEqual(len(set(e[0] for e in a["items"] + b["items"])), 1024)
        self.assertEqual(prepare.normalize("  Test     tEXt\n"), "test text")
        with TemporaryDirectory() as t:
            path = Path(t) / "manifest.json"
            path.write_bytes((audit.ROOT / "manifest.json").read_bytes() + b" ")
            with self.assertRaises(AssertionError):
                audit.manifest(path)

    def test_skip_repeated_question(self):
        ranked = sorted(range(6), key=lambda i: prepare.base.key("sample","squad",i))
        names = ["AAA", "b", " aAa ", "c d", "C   D", "e"]
        pool = list(zip(ranked, names))
        old, new, n = prepare.select(pool[::-1],"squad",size=2)
        self.assertEqual(n, 2)
        self.assertEqual(old, pool[:2])
        self.assertEqual(new, [pool[3],pool[5]])
        with self.assertRaises(AssertionError):
            prepare.select(pool[:-1],"squad",size=2)

    def test_pins(self):
        self.assertEqual(audit.panel.qa.adapter_digest(), stage.ADAPTER)
        code = stage.generate()
        self.assertEqual(audit.sha256(code).hexdigest(),
                         "cb721ec315ffc4e0ee2db6c1a1288880297a90ebb0d1ddb6f8c9d5a3b98ff909")
        self.assertIn(b"fresh_driver=", code)
        self.assertEqual(sum(audit.order(i)[0] == "int8" for i in range(64)),32)

    def test_same_overall_score_different_pv_delta(self):
        rows = []
        for i in range(6):
            def result(b):
                return [int(b),float(b),2]
            rows.append({
                "domain":"squad", "item":str(i), "cluster":str(i//2),
                "scores":{"native":result(i<4),"c8":result(i<5),"pv":result(0<i<=4)},
                "ms":{"native":[3,5,9],"c8":[3,3,6],"pv":[2,3,5]},
            })
        s = audit.summarize(rows, "squad")
        self.assertEqual(s["units"],3)
        self.assertEqual(s["paired"]["pv-native"]["delta_pp"], [0.,0.])
        self.assertEqual(s["paired"]["pv-native"]["gained"],1)
        self.assertEqual(s["paired"]["pv-native"]["lost"],1)
        self.assertEqual(s["paired"]["pv-c8"]["gained"],0)
        self.assertEqual(s["paired"]["pv-c8"]["lost"],1)
        self.assertEqual(s["c8_over_pv"],[1.5,1,1.2])
        other = deepcopy(rows)
        for row in other:
            row["domain"]="hotpot"
        self.assertEqual(audit.summarize(other,"hotpot")["units"],6)
        with self.assertRaises(AssertionError):
            audit.summarize(rows + other,"squad")


if __name__ == "__main__":
    unittest.main()
