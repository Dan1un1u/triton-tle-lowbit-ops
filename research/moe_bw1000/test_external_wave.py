"""Only the exact scored FP16 endpoint can replace the old isolated comparison."""
import unittest
from copy import deepcopy
from pathlib import Path
import json
from milestone import external_wave


class Endpoint(unittest.TestCase):
    def setUp(self):
        op=json.loads((Path(__file__).parent/"evidence/m261-op.json").read_bytes())
        self.assertIsNone(external_wave(op))
        used=op["build"]
        self.item=dict(mode=20,name="direct_four",lds=16384,blocks=4,bytes=288*1024**2,
                       source=used["source"],sha256=used["binary"],isa=used["isa"],finite=op["affine"])
        for a,b in zip(op["site_checks"].values(),op["public_wave"],strict=True):
            assert b["scores"]["direct_four"]["elements"]==0
            a["vendor"]["l2"]["swiglu_wave_restore_l2_to_verified"]=b["scores"]["direct_four"]["l2_from_control"]
            a["vendor"]["boundary_binaries"]["wave_restore"]=self.item
        op["timing"]["vendor/runs/swiglu"]["entries"]["wave_restore"]=op["public_time"]["entries"]["direct_four"]
        self.op=op

    def test_evidence(self):
        self.assertEqual(external_wave(self.op),self.item)
        self.item["finite"]["unsafe"]=1
        with self.assertRaises(AssertionError):external_wave(self.op)

    def test_cannot_substitute(self):
        for change in (dict(bytes=192*1024**2),dict(mode=10),dict(lds=0),dict(blocks=6)):
            row=deepcopy(self.op)
            row["site_checks"]["0"]["vendor"]["boundary_binaries"]["wave_restore"].update(change)
            with self.assertRaises(AssertionError):external_wave(row)

    def test_no_silent_fallback(self):
        self.op["timing"]["vendor/runs/swiglu"]["entries"].pop("wave_restore")
        with self.assertRaises(AssertionError):external_wave(self.op)

    def test_external_build_is_not_an_engine_cost(self):
        from cold_cost import split_builds
        public=self.op["build"]
        pair={"model":{"binary":"B"},"ffn_public_wave":public}
        release={"model":"B"}
        a,b=split_builds(pair,release,self.item)
        self.assertEqual(a,{"model":{"binary":"B"}})
        self.assertEqual(b,{"ffn_public_wave":public})
        with self.assertRaises(AssertionError):split_builds(pair,release,None)
        with self.assertRaises(AssertionError):split_builds(pair,release,dict(self.item,isa="a"*64))
        with self.assertRaises(AssertionError):split_builds(dict(pair,other={"binary":"X"}),release,self.item)
