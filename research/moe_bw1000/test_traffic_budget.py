import json
from pathlib import Path
import unittest

from traffic_budget import record,audited,ceiling_view


HERE=Path(__file__).resolve().parent/"evidence"


class TestBudget(unittest.TestCase):
    def test_measurement(self):
        data=audited(HERE,"m235")
        assert data==json.loads((HERE/"m235-budget.json").read_bytes())
        pf=data["prefill"]
        self.assertEqual([x["sites"]for x in data["chunk"]],[48]*4)
        self.assertEqual(pf["rows"],12582912)
        self.assertEqual(pf["padded_rows"],451648)
        self.assertEqual(pf["stage"]["gate_swiglu"]["write"],18*2**30)
        self.assertEqual(pf["stage"]["down"]["write"],48*2**30)
        self.assertEqual(data["boundaries_bytes"]["removed_merge_buffer_roundtrip"],188*64*2**20)
        self.assertEqual(data["decode"]["tail"]["weight_bytes"],6096*12*2**20)

    def test_grid_bound(self):
        cap=dict(groups=128,threads=512,waves_per_cu=16,blocks_per_cu=2,grid_waves=1024)
        self.assertEqual(ceiling_view(cap,80)["combined_avg_limit"],12.8)
        self.assertEqual(ceiling_view(cap,32)["combined_avg_limit"],16)
        with self.assertRaises(AssertionError):
            ceiling_view(dict(cap,groups=129),80)

    def test_bad_rows(self):
        load=lambda tail:json.loads((HERE/("m235"+tail+".json")).read_bytes())
        for item in ("full","tier"):
            fixed=load("ab")
            fixed["projection_audit"]["load"]["by_chunk"][2]["variants"][item]["rows"]-=1
            with self.assertRaises(AssertionError):
                record(fixed,load("ab-timing"))


if __name__=="__main__": unittest.main()
