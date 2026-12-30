"""Host checks for the optional M222 encoder and the original JIT contract."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from test_issue_controls import data
from test_grid import lab
from ffn_encoder_live import valid,validate,require_audit,BASE,NEW,TEXT
from ffn_grid_compare import control,recipe,ARM,allowed
from ffn_recipe import own_proof
from ffn_duet_live import validate as validate_down


def pair():
    x=lab(data("m224op-op"))
    y=deepcopy(x)
    v=data("m222-op")
    y["binaries"]["p_duet"]["encode"]=deepcopy(v["binaries"]["guarded"])
    y["encoding"]=dict(program=v["binaries"]["guarded"],text=v["text"]["guarded"],
                       name="guarded",arithmetic=v["arithmetic"])
    return x,y


class EncoderTests(unittest.TestCase):
    def test_locked_binary(self):
        x,y=pair()
        self.assertEqual(x["reference"]["encode"],BASE)
        validate(y)
        validate_down(y["down_issue"],y["binaries"])
        base=x["reference"]
        own_proof("p_duet",{"kernels":{"pack4_kn":base["gate"]}},base,y["binaries"]["p_duet"])
        with self.assertRaises(AssertionError):
            own_proof("p_issue",{"kernels":{"pack4_kn":base["gate"]}},base,y["binaries"]["p_duet"])
        y["encoding"]["arithmetic"]["differences"]=1
        with self.assertRaises(AssertionError): validate(y)
        y["binaries"]["p_duet"]["encode"]["sha256"]="0"*64
        with self.assertRaises(AssertionError): validate_down(y["down_issue"],y["binaries"])
        with self.assertRaises(AssertionError): valid(BASE,data("m222-op")["binaries"]["biased"])

    def test_grid_isolates_encoder(self):
        x,y=pair()
        c=control(x,y,"d"*64)
        self.assertEqual(c["changed"],["encode"])
        plan=dict(arms=["s296",ARM],task="natural",decode_pair="rgt",pool_pairs=1,
                  comparison=c,packed_decode=164,audit_dev=True,
                  proof=dict(sha256="a"*64,binaries={ARM:x["binaries"]["p_duet"]}))
        self.assertEqual(allowed(plan),(0,4))
        self.assertEqual(recipe(plan,0)["proof"]["binaries"][ARM]["encode"],BASE)
        self.assertEqual(recipe(plan,4)["proof"]["binaries"][ARM],y["binaries"]["p_duet"])
        with self.assertRaises(AssertionError): recipe(plan,3)
        with self.assertRaises(AssertionError): control(y,x,"a"*64)

    def test_audit_must_cover_all_rows(self):
        r=data("m224ab")["projection_audit"]
        ref=data("m224op-op")["reference"]
        require_audit(r,ref)
        r["binaries"]["encode"]=NEW
        with self.assertRaises(AssertionError): require_audit(r,ref)
        row=r["verified"]
        row["reference"]["encode"]=BASE
        row.update(encode_elements=192*65536*768,scale_elements=192*65536)
        require_audit(r,ref)
        row["scale_elements"]-=1
        with self.assertRaises(AssertionError): require_audit(r,ref)

    def test_cli(self):
        import launch
        from moe_runs import commands
        a=SimpleNamespace(workspace=Path("tmp"),gpu="gpu",ref_src=Path("src"),
            cases=Path("primary"),reference=Path("s296-lock"),inputs=None,stage="proof",
            print_only=True,candidate="p_duet",tail=164,panel=None,prefix="lab-",
            encode_schedule="guarded",down_schedule="offset5")
        cmd=list(commands(a))[0][3:]
        self.assertIn("--encode-schedule",launch.parse(cmd).extra)
        a.stage="counters"
        self.assertIn("--encode-schedule",list(commands(a))[0])
        a.candidate="p_issue"
        with self.assertRaises(ValueError): list(commands(a))


if __name__=="__main__": unittest.main()
