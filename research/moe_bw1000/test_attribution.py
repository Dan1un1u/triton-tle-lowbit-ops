import contextlib
import copy
from io import StringIO
import json
from pathlib import Path
import unittest

from crossover import conditional
import launch
import stage_attribution


OPTS = ("--gpu render --ref-src ref --root jobs --cases cases --out job --telemetry "
        "--arms s296 p_duet+cross --decode-pair rgt --op-proof op --decode-proof dec "
        "--packed-decode 164 --compact-proof co --dev-crossover pair checkout "
        "--audit-dev --limit 16").split()


class Attribution(unittest.TestCase):
    def test_diagnostic_only(self):
        for flags in ([],["--candidate-first"]):
            job=launch.parse(OPTS+flags+["natural"])
            self.assertTrue(job.dev_crossover)
            self.assertFalse(job.issue_serving)
            self.assertEqual(job.candidate_first,bool(flags))
        bad=["--issue-serving","--panel x","--limit 384","--limit 8",
             "--budget-grid","--schedule-control grid","--value-audit","--device-crossover",
             "--selection-lock selection","--profile-pair","--solo-decode rgt",
             "--packed-decode 64","--packed-decode 160","--mirror-product"]
        for flag in bad:
            with self.subTest(flag=flag),contextlib.redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                launch.parse(OPTS+flag.split()+["natural"])
        for flag in ("--telemetry","--audit-dev"):
            with contextlib.redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                launch.parse([s for s in OPTS if s!=flag]+["natural"])

    def test_same_graph_and_same_prefill(self):
        rows=[[101+n,99+n,91+n,87+n] for n in range(16)]
        effect=conditional(rows)
        self.assertEqual(effect["prefill_on_slot_ms"],[10.,12.])
        self.assertEqual(effect["slot_after_prefill_ms"],[2.,4.])
        self.assertEqual(effect["balanced_means_ms"],[[10.,12.,2.,4.]]*4)
        self.assertEqual(effect["prefill_effect"],11.)
        self.assertEqual(effect["slot_effect"],3.)
        self.assertEqual(effect["interaction"],-2.)
        with self.assertRaises(AssertionError):
            conditional(rows[1:])

    def test_incomplete_sequence(self):
        self.assertEqual(stage_attribution.ORDER,(False,True,True,False))
        with self.assertRaises(AssertionError):
            stage_attribution.summarize([{}]*3,{},{})


class CrossedRecords(unittest.TestCase):
    ev = Path(__file__).with_name("evidence")

    @classmethod
    def setUpClass(cls):
        def load(name):
            return json.loads((cls.ev/name).read_bytes())
        cls.records=[load(f"m264{i}-stages.json") for i in "abcd"]
        cls.lock=load("m260selection.json")
        cls.control=load("m260-loads.json")["m260op"]

    def test_observation_provenance(self):
        q=stage_attribution.review(self.ev)
        self.assertTrue(q["diagnostic"])
        self.assertEqual(len(q["processes"]),4)
        self.assertEqual(len(q["conditional_decode_ms"]),4)
        for item in q["sensitivity"].values():
            self.assertFalse(item["measured"])
            self.assertGreater(item["speedup"],2.10)
            self.assertGreater(item["slack_ms"],30)
            self.assertLess(item["slack_ms"],50)
        for r in self.records:
            self.assertEqual(r["crossover"]["study"],"5c03fc8e94fdabb13b8a7c92069c3139366e6f66")
            self.assertEqual(r["source"],"857035f842b27018fa41a98dc591e60a0f6a47df")
            self.assertNotEqual(r["driver"],r["crossover"]["control"]["original_driver"])
            self.assertEqual(r["crossover"]["matched"],64)
            self.assertEqual(len(r["crossover"]["traces"]),3)
        for arm in q["processes"]:
            self.assertAlmostEqual(arm["decode_s"][0]+arm["decode_s"][1],arm["decode_s"][3])
            self.assertGreater(arm["prefill_s"][0],150)
            self.assertLess(abs(arm["prefill_s"][1]),3)

    def test_conflicting_observations(self):
        for mode in ("pool","duplicate","nodes","duration","weight","time_group","evidence"):
            case=copy.deepcopy(self.records)
            row=case[1]["crossover"]
            timeline=row["traces"]["squad"]["arms"]["s296"]
            if mode=="pool":
                case[1]["capture_order"]=[0,1]
            if mode=="duplicate":
                case[1]=case[2]
            if mode=="nodes":
                timeline["components"]["gate"]["by_site_ms"].pop()
            if mode=="duration":
                timeline["components"]["router"]["ms"]+=.01
            if mode=="weight":
                case[1]["loaded"]["wave_budget"]={}
            if mode=="time_group":
                row["phase_ms"]["decode_s"]["balanced_means_ms"][0][0]+=.5
            if mode=="evidence":
                row["observations"]=self.records[0]["crossover"]["observations"]
            with self.subTest(mode=mode), self.assertRaises(AssertionError):
                stage_attribution.summarize(case,self.lock,self.control)


if __name__=="__main__":
    unittest.main()
