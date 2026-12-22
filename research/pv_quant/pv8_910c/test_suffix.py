"""CPU regression tests for short-answer position and suffix diagnostics."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import unittest

import pack_results
import answer_positions
import suffix_audit as audit
import suffix_live as live


def fake_row(item, outcome, cluster):
    return dict(
        domain="squad", item=item, cluster=cluster, native=[1,1],
        changed=[[1]*48]*2, same=[0,1,2,3],
        scores={k:[value,value,5] for k,value in zip(live.ARMS,outcome,strict=True)},
    )


class Protocol(unittest.TestCase):
    def test_balance(self):
        orders = live.ORDERS
        for j in range(4):
            self.assertCountEqual((o[j] for o in orders), live.ARMS)
        transitions = Counter((x,y) for o in orders for x,y in zip(o,o[1:]))
        self.assertEqual(transitions, Counter(permutations(live.ARMS,2)))

    def test_pairing(self):
        a = fake_row("a",(1,1,0,1),"same")
        b = fake_row("b",(0,0,0,1),"same")
        d = audit.analyze([a,b])
        self.assertEqual((d["units"],d["n"]),(1,2))
        effects = d["comparisons"]
        self.assertEqual(effects["suffix_vs_two_pv"],[[75.,75.]]*3)
        self.assertEqual(effects["repeat_vs_pv"][0],[-50.,-50.])
        with self.assertRaises(AssertionError):
            audit.analyze([a,a])

    def test_empty_locations(self):
        v = answer_positions.score([])
        self.assertEqual(v["n"],0)
        self.assertIsNone(v["vs_native"])
        self.assertIsNone(v["vs_c8"])

    def test_direction(self):
        p = answer_positions.score([[[0,.2],[1,1],[1,1]], [[1,1],[0,.8],[1,1]]])
        self.assertEqual(p["vs_native"], [1,0,50.,40.])
        self.assertEqual(p["vs_c8"], [1,0,50.,10.])

    def test_activation_predicate(self):
        phrase = "expanded = stage_value and live_probe.MODE != 'int8'"
        edited = live.transform("c8_live_joint.py",phrase,"")
        self.assertIn("or live_probe.RESTORE_LAST",edited)
        with self.assertRaises(AssertionError):
            live.transform("c8_live_joint.py",phrase+"\\n"+phrase,"")

    def test_immutable_adapter(self):
        self.assertEqual(live.PARENT, audit.fresh.sha256(audit.fresh.stage_fresh.generate()).hexdigest())
        self.assertEqual(live.BASE, pack_results.S8)
        self.assertTrue(Path(live.__file__).is_file())


if __name__=="__main__":
    unittest.main()
