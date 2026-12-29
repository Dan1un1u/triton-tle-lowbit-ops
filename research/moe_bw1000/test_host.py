"""CPU-only negative controls for attribution and AB/BA receipts, no model inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import flow
import tally


def load():
    return tally.read(tally.ROOT/"bw1000_pv/promotion_evidence/s296/s296bridge/solo.json")


class AuditTest(unittest.TestCase):
    def test_archive(self):
        r=load()
        q=tally.fixed_receipt(r,Path(__file__))
        self.assertEqual(q["trials"],16)
        for field,val in (("graph_replays",126),("frozen_output_steps",0)):
            z=copy.deepcopy(r)
            z["samples"][-1]["audit"][field]=val
            with self.assertRaises(AssertionError):
                tally.fixed_receipt(z,Path(__file__))
        r["samples"][0]["audit"]["producer"]["method"]="q32_vec2_rcp"
        with self.assertRaises(AssertionError):
            tally.fixed_receipt(r,Path(__file__))

    def test_split(self):
        r=load()
        cfg=dict(arms=["s296","test"],overlay={},ref={"source":tally.REVS["s296"]},
                 study={"source":"synthetic"},proof={"sha256":"mock","libraries":{},
                                                   "binaries":{"test":{"down":"mock"}}})
        r.update(arm="ffn",arms=cfg["arms"],order="alternating",ffn_proof=cfg["proof"])
        r["median"]={k:{t:tally.st.median(x[t] for x in r["samples"]) for t in tally.T} for k in cfg["arms"]}
        for key,start in (("warmup",-2),("samples",0)):
            orig=r[key][-2:] if key=="warmup" else r[key]
            r[key]=[]
            for i,row in enumerate(orig,start):
                for arm in cfg["arms"][::-1 if i%2 else 1]:
                    x=dict(row,arm=arm,pair=i)
                    if arm!="s296":
                        x["ffn"]={"calls":192,"arm":arm,"binaries":{"down":"mock"}}
                    r[key].append(x)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"requests.json"
            f.with_name("ffn-plan.json").write_text(json.dumps(cfg))
            f.write_text(json.dumps(r))
            out=tally.screen(f)
            self.assertEqual(out["comparisons"]["test"]["wall_s"]["mean_saved_ms"],0)
            self.assertEqual(out["comparisons"]["test"]["identical_sequences"],16)
            for what in ("order","binary","calls"):
                x=copy.deepcopy(r)
                if what=="order":
                    x["samples"][:2]=reversed(x["samples"][:2])
                elif what=="binary":
                    x["samples"][1]["ffn"]["binaries"]["down"]="invalid"
                else:
                    x["samples"][1]["ffn"]["calls"]=191
                f.write_text(json.dumps(x))
                with self.assertRaises(AssertionError):
                    tally.split(f)

            pair=copy.deepcopy(cfg)
            pair["arms"]=r["arms"]=["s296","test+cross"]
            proof=pair["proof"]
            proof["norm"]={"rowparity":{"sha256":"p"}}
            proof["binaries"]["test+cross"]=proof["binaries"].pop("test")
            r["ffn_proof"]=proof
            r["median"]["test+cross"]=r["median"].pop("test")
            r["ffn_norm_proof"]=dict(mode="shadow",verified=True,calls=188,final=4,
                                      code={"sha256":"p"},changes=[0,0,0])
            for row in r["warmup"]+r["samples"]:
                active=row["arm"]!="s296"
                if active: row["arm"]=row["ffn"]["arm"]="test+cross"
                row["audit"]=copy.deepcopy(row["audit"])
                row["audit"]["mixer"]["calls"]=4 if active else 192
                row["audit"]["mix_norm"]=dict(mode="rowparity" if active else "split",verified=True,
                    calls=188 if active else 0,final=4 if active else 0,code={"sha256":"p"})
            f.with_name("ffn-plan.json").write_text(json.dumps(pair))
            f.write_text(json.dumps(r))
            data,_=tally.split(f)
            self.assertNotIn("mix_norm",data["s296"]["samples"][0]["audit"])
            self.assertIn("mix_reference",data["test+cross"])
            r["ffn_norm_proof"]["changes"][2]=1
            f.write_text(json.dumps(r))
            with self.assertRaises(AssertionError): tally.split(f)

    def test_shapes(self):
        self.assertEqual(flow.tensor("encode"),(96*2**20,48*2**20+65536*4))
        self.assertEqual(flow.tensor("down")[1],256*2**20)
        self.assertEqual(flow.tensor("mix")[1],32*2**20)


if __name__=="__main__":
    unittest.main()
