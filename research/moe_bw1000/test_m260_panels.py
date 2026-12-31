"""Regression checks for the two pre-registered M260 panels."""
import json
from pathlib import Path
import unittest

import panel_figure
import research_check


EV = Path(__file__).with_name("evidence")
ARM = "p_duet+cross"


def read(suffix):
    return json.loads((EV / ("m260"+suffix+".json")).read_bytes())


class Formal(unittest.TestCase):
    def test_two_panels_not_one_average(self):
        checked = research_check.check(EV, "independent", "m260")
        self.assertEqual(checked["loaded_jobs"], 8)
        self.assertEqual(checked["candidate"], ARM)
        self.assertEqual(checked["observed_decode_layer_steps"], 97536)
        for key, estimate, full, low in (("primary", 2.15324039, 193.449, -1.3021),
                                          ("independent", 2.13127735, 162.179, -2.6042)):
            v = checked[key]
            self.assertAlmostEqual(v["ratio"], estimate, places=7)
            self.assertAlmostEqual(v["saved_ms"], full, places=3)
            self.assertTrue(v["both_lower_bounds_meet_target"])
            self.assertTrue(v["positive_by_shard"])
            self.assertEqual(v["same_outputs"], 384)
            self.assertAlmostEqual(v["native_lower95_pp"], low, places=4)
            self.assertGreater(v["native_lower95_pp"], -3.)

    def test_per_task_and_per_stage(self):
        for k, hits, native, wins, losses in (("x", [90,57,47], [92,56,46],14,14),
                                             ("d", [92,57,52], [90,60,46],16,11)):
            a = read(k+"-aggregate")
            self.assertEqual(a["sequence_differences"],0)
            self.assertEqual(a["replays"],127)
            stats = a["summary"]
            for arm, expected in ((ARM,hits),("s296",hits),("native",native)):
                table = stats["arms"][arm]["tasks"]
                self.assertEqual([table[d]["hits"] for d in ("hotpot","squad","lookup")], expected)
                self.assertEqual(table["all"]["hits"],sum(expected))
            tasks = stats["pairs"][ARM+"_vs_native"]["tasks"]["all"]
            self.assertEqual((tasks["won"],tasks["lost"]),(wins,losses))
            delta = stats["pairs"][ARM+"_vs_s296"]["speed"]
            self.assertEqual(delta["prefill_s"]["wins"],384)
            self.assertEqual(delta["wall_s"]["wins"],384)
            self.assertAlmostEqual(delta["prefill_s"]["saved_ms"],158.37 if k=="x" else 158., places=2)
            self.assertAlmostEqual(delta["decode_s"]["saved_ms"],3.79 if k=="x" else 35.39, places=2)
            self.assertEqual(a["timing"]["wall_s"]["blocks_faster"],24)
            self.assertLess(0,min(a["timing"]["wall_s"]["order_means_ms"]))

    def test_figure_rejects_mixed_panels(self):
        lock, x, old_blocks = read("selection"), read("x-aggregate"), read("drobust")
        self.assertNotEqual(lock["primary"], lock["independent"])
        with self.assertRaises(AssertionError):
            research_check.audit_panel(lock,x,old_blocks,"independent",ARM)
        panel_figure.data(EV, False, "m260")

    def test_clean_install_keeps_one_down_layout(self):
        results = research_check.check(EV, "rebuild", "m260")
        self.assertEqual(results["loaded_jobs"],10)
        self.assertAlmostEqual(results["clean_ratios"]["routed"],1.769,places=3)
        self.assertEqual(read("rebuild")["tensors"]["different"],0)
        self.assertEqual(read("rebuild")["tensors"]["archives"],6)
        solo = read("deploy")
        self.assertEqual(solo["packing"]["extra_allocated"],0)
        self.assertEqual(solo["single_copy"]["copies"],1)
        self.assertEqual(solo["checked"]["standalone"]["identical_to_s296"],384)
        for k,v in (("packing",{"extra_allocated":9*2**30}),("single_copy",{"copies":2})):
            changed = dict(solo, **{k:dict(solo[k],**v)})
            with self.assertRaises(AssertionError):
                research_check.audit_replica(read("selection"),read("d-aggregate"),changed,ARM)
        panel_figure.data(EV,True,"m260")


if __name__=="__main__":
    unittest.main()
