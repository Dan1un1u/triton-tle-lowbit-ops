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

    def test_mixed_binary(self):
        op=variant()
        op["binaries"]["p_duet"]["gate"]["vgprs"]=149
        with self.assertRaises(AssertionError): down.validate(op["down_issue"],op["binaries"])


if __name__=="__main__": unittest.main()
