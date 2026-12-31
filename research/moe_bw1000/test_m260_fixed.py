"""Offline replay of the matched graph intervention and its subsequent release."""
import json
from pathlib import Path
import unittest

import achieved
import counter_figure
import grid_audit
import milestone
import profile_figure
import research_check
import traffic_budget


EV = Path(__file__).with_name("evidence")


def data(tag):
    return json.loads((EV/("m260"+tag+".json")).read_bytes())


class Current(unittest.TestCase):
    def test_immutable_handoff(self):
        item = research_check.check(EV,"fixed","m260")
        self.assertEqual(item["source"], "857035f842b27018fa41a98dc591e60a0f6a47df")
        self.assertEqual(item["loaded_jobs"],6)
        self.assertEqual(item["counter_lds_and_wave_limits"]["encode_p_duet"],(20480,12))

    def test_registered_machine_code_not_grid_control(self):
        a = data("op-op")
        b = json.loads((EV/"m258op-op.json").read_bytes())
        old = json.loads((EV/"m258base-op.json").read_bytes())
        self.assertEqual(a["binaries"]["p_duet"],b["binaries"]["p_duet"])
        self.assertEqual(a["wave_budget"],b["wave_budget"])
        self.assertNotEqual(a["binaries"]["p_duet"],old["binaries"]["p_duet"])
        self.assertEqual(grid_audit.audit("m258")["direct_gate"],"both4")

    def test_cross_python_accounting(self):
        keys = ("ab","ab-timing","op-op","-pmc","-dpmc")
        self.assertEqual(milestone.combine(*map(data,keys)),data("-accounting"))
        self.assertEqual(milestone.trace_sum([1e18,1.,-1e18]),0.)

    def test_previous_trace_records_remain_exact(self):
        for tag in ("m118", "m140", "m183", "m183r", "m260"):
            with self.subTest(tag=tag):
                def get(suffix):
                    return json.loads((EV/(tag+suffix+".json")).read_bytes())
                old = get("-accounting")
                fresh = milestone.timings(get("ab"),get("ab-timing"))
                self.assertEqual(fresh,{key:old[key] for key in fresh})

    def test_traffic_and_rates(self):
        a = traffic_budget.audited(EV,"m260")
        self.assertEqual(a["prefill"]["sites"],192)
        ratios = achieved.collect(EV)
        self.assertEqual(ratios["clock_diagnostic"]["encode"]["release_lds"],20480)
        self.assertGreater(ratios["prefill"]["encode_p_duet"]["relative_to_copy"],1.)

    def test_figures_bound_to_inputs(self):
        acc,screen,ref = profile_figure.source(EV,"m260")
        self.assertEqual(screen["candidate"], "p_duet+cross")
        self.assertEqual(ref["swiglu"]["implementation"], "wave_restore")
        self.assertEqual(ref["gate_wide"]["implementation"], "wide_padded")
        self.assertEqual(counter_figure.derive(EV,EV)[0],acc["study"])
