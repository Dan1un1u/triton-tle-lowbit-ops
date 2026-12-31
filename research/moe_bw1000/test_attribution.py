import contextlib
from io import StringIO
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


if __name__=="__main__":
    unittest.main()
