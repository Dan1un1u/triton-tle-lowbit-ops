"""Host-only admission checks against measured code object identities."""
import json
import unittest
from pathlib import Path
import ffn_issue_live as gate
import ffn_duet_live as down
from ffn_hcu_stripes import certify

DIR=Path(__file__).resolve().parent/"evidence"


def data(name):
    return json.loads((DIR/(name+".json")).read_bytes())


def variant():
    # A synthetic serving record for the experimentally measured M216 layout.
    op=data("m215op-op")
    rec=op["gate_issue"]
    v=data("m216")["projections"]["gate"]["twin"]
    rec.update(vgprs=157,after=v["binary"],code=v["code"])
    rec["schedule"].update(gate_recipe="twin",variant="twin",base="publish8",format="stripe",
                           extra_registers=20,xpair=True,wpair=False,coverage=certify("stripe"),
                           saved_lds_writes=31)
    for k in ("p_issue","p_duet"):
        op["binaries"][k]["gate"].update(sha256=v["binary"],vgprs=157)
    return op


class TestIssue(unittest.TestCase):
    def test_scheduled_stores(self):
        # Independent M253 lab objects. Synthesize only the future serving
        # envelope. Neither the control nor this test runs an inference.
        x=data("m253-write")
        old=data("m243op-op")
        for role in ("gate","down"):
            raw=x[role]
            proof=old[role+"_issue"]
            s=dict(raw["banks"])
            if role=="gate":s["gate_recipe"]="write_s"
            else:proof["key"]="write_s"
            proof.update(after=raw["binary"],code=raw["code"],schedule=s)
            old["binaries"]["p_duet"][role]["sha256"]=raw["binary"]
            if role=="gate":
                old["binaries"]["p_issue"][role]["sha256"]=raw["binary"]
        gate.validate_rounding(old)
        for k,mod in (("gate",gate),("down",down)):
            proof=old[k+"_issue"]
            mod.validate(proof,old["binaries"])
            for field,v in (("modifies","x"),("sites",1),("cache_policy","glc"),("control_asm","0"*64)):
                s=dict(proof["schedule"],**{field:v})
                with self.assertRaises(AssertionError):
                    mod.validate(dict(proof,schedule=s),old["binaries"])

    def test_legacy(self):
        op=data("m215op-op")
        self.assertEqual(gate.identity(op["gate_issue"]),"publish8")
        gate.validate(op["gate_issue"],op["binaries"])
        down.validate(op["down_issue"],op["binaries"])
        op["gate_issue"]["schedule"]["gate_recipe"]="twin"
        with self.assertRaises(AssertionError): gate.validate(op["gate_issue"],op["binaries"])

    def test_stripe(self):
        op=variant()
        gate.validate(op["gate_issue"],op["binaries"])
        down.validate(op["down_issue"],op["binaries"])
        for field,wrong in (("xpair",False),("wpair",True),("coverage",{}),("saved_lds_writes",32)):
            rec=variant()["gate_issue"]
            rec["schedule"][field]=wrong
            with self.assertRaises(AssertionError): gate.validate(rec,op["binaries"])

    def test_combined(self):
        v=data("m241")["projections"]["gate"]["both4"]
        self.assertEqual(v["code"],gate.JOINT["both4"][0])
        op=variant()
        rec=op["gate_issue"]
        rec.update(code=v["code"],after=v["binary"])
        for name in ("p_issue","p_duet"):
            op["binaries"][name]["gate"]["sha256"]=v["binary"]
        rec["schedule"].update(gate_recipe="both4",joint_schedule="both4",
                               arithmetic="both",short_variant="stream2")
        # Reusing the (otherwise valid) long expert receipt must be rejected.
        with self.assertRaises(AssertionError):gate.validate(rec,op["binaries"])
        q=data("m241")["signed_inverse"]["both"]
        op["signed_inverse"]={"both":q}
        gate.validate_rounding(op)
        for key,value in (("mismatch",1),("pair",False),("tested",65279)):
            op["signed_inverse"]["both"]=dict(q,**{key:value})
            with self.assertRaises(AssertionError):gate.validate_rounding(op)

    def test_short_experts(self):
        op=data("m235op-op")
        k=data("m230")["projections"]["down"]["only64"]
        proof=op["down_issue"]
        proof.update(key="only64",code=k["code"],after=k["binary"])
        proof["schedule"].update(tail="only64",tail_depth=[0,4],tail_dots=0,full="offset5")
        op["binaries"]["p_duet"]["down"]["sha256"]=k["binary"]
        down.validate(proof,op["binaries"])
        for key,val in (("tail","quad"),("tail_depth",[4,4]),("tail_dots",4),("full","delay4")):
            bad=dict(proof,schedule={**proof["schedule"],key:val})
            with self.assertRaises(AssertionError):down.validate(bad,op["binaries"])

    def test_mixed_binary(self):
        op=variant()
        op["binaries"]["p_duet"]["gate"]["vgprs"]=149
        with self.assertRaises(AssertionError): down.validate(op["down_issue"],op["binaries"])


if __name__=="__main__": unittest.main()
