"""Deliberately scramble same-ELF budgets and unpaired job identities."""
import json
import unittest
import development_limits as dl


def evidence(key):
    return json.loads((dl.HERE/(key+".json")).read_bytes())


class Development(unittest.TestCase):
    def test_fixture_and_operator(self):
        out=dl.snapshot()
        self.assertNotIn("estimated_speedup",out)
        self.assertGreater(out["subgraph"]["operator_only"]["routed"]["ratio"],1.7)
        self.assertGreater(out["separate_swiglu"]["ratio"],1.)
        self.assertLess(out["separate_swiglu"]["ratio"],1.2)
        self.assertGreater(out["separate_swiglu"]["control_unquantized_l2_range"][0],.01)
        self.assertLess(out["separate_swiglu"]["worst_l2"],.01)
        self.assertLess(out["subgraph"]["relative_l2"]["internal"],.01)
        for row in out["individual_contrasts"].values():
            self.assertEqual(row["paired"]["prefill"]["wins"],16)
            self.assertGreater(row["paired"]["prefill"]["ci"][0],0.)
        self.assertEqual(out["launch_estimates_only"]["joint"]["calls"],188)

    def test_reject_mixed_runs(self):
        p=evidence("m243op-op")
        q=evidence("m243base-op")
        base=evidence("m235-budget")
        for key,value in (("fixture","other"),("bus",q["bus"]+1),("study","other")):
            with self.assertRaises(AssertionError):
                dl.endpoint(q,dict(p,**{key:value}),base)
        with self.assertRaises(AssertionError):
            dl.endpoint(p,q,base)
        public=evidence("m244-op")
        public["public_wave"][-1]["scores"]["pair_stream"]["elements"]=1
        with self.assertRaises(AssertionError):
            dl.public_boundary(public,p)

    def test_wrong_encoder_and_reversed_dictionary(self):
        z=evidence("m235")
        for role in dl.METRICS:
            stat=z["stats"][role]
            stat["means_ms"]=dict(reversed(stat["means_ms"].items()))
        self.assertGreater(dl.stage_credit(z,"encode")["paired"]["prefill"]["saved_ms"],2)
        x=evidence("m246-op")
        x["binaries"]["encode"]["sha256"]="wrong"
        with self.assertRaises(AssertionError):
            dl.launch_contrast(x,evidence("m235-budget"),x["index"])


if __name__=="__main__": unittest.main()
