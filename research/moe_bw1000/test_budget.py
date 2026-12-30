"""Check launch-only contrasts and reject relabelled budgets on a CPU."""
import unittest
from copy import deepcopy
import ffn_budget as b
from test_issue_controls import data


def setup():
    images=data("m235op-op")["binaries"]
    a=data("m246-op")
    live=dict(arms=["s296",b.ARM],task="natural",audit_dev=True,
              pool_pairs=1,packed_decode=164,decode_pair="rgt",budget_grid=True,
              proof=dict(binaries={k+"+cross":images[k] for k in ("p_top8","p_issue","p_duet")},
                         norm={"rowparity":a["binaries"]["joint"]},wave_budget=b.expected("norm4-code3")))
    return a,live


class TestSettings(unittest.TestCase):
    def test_lab_table(self):
        a,p=setup()
        self.assertEqual(b.allowed(p),(0,1,2,3))
        before=p["proof"]["binaries"]
        old=None
        for z in range(4):
            q=b.active(p,z)["proof"]
            self.assertIs(q["binaries"],before)
            now=q["wave_budget"]["roles"]
            if old:
                self.assertEqual([k for k in b.ROLES if now[k]!=old[k]],[b.ROLES[z-1]])
            old=now
            for role in b.ROLES:
                item=dict(now[role])
                k="normal" if z<=b.ROLES.index(role) else ("three" if role=="encode" else "four")
                self.assertEqual(item.pop("program"),a["binaries"][role])
                item["shared"]=item.pop("dynamic_lds")
                self.assertEqual(item,a["limits"][role][k])
        self.assertEqual(p["proof"]["wave_budget"]["policy"],"norm4-code3")
        for key in ("issue_serving","panel","comparison","value_audit","standalone"):
            with self.assertRaises(AssertionError):b.allowed(dict(p,**{key:True}))

    def test_all_launches(self):
        _,p=setup()
        proof=p["proof"]
        actual=dict(arm=b.ARM,binaries=proof["binaries"][b.ARM],
                    wave_budget=dict(**proof["wave_budget"],calls=b.VISITS))
        b.require(proof,actual)
        for k in b.ROLES:
            bad=deepcopy(actual)
            bad["wave_budget"]["calls"][k]-=1
            with self.assertRaises(AssertionError):b.require(proof,bad)
            bad=deepcopy(actual)
            bad["wave_budget"]["roles"][k]["dynamic_lds"]+=16
            with self.assertRaises(AssertionError):b.require(proof,bad)
        with self.assertRaises(AssertionError):b.require({},actual)

    def test_resources_part_of_lock(self):
        from study_protocol import projection_signature as sign
        a=data("m235op-op")
        _,p=setup()
        x=p["proof"]["binaries"],a["gate_issue"],a["down_issue"]
        self.assertEqual(len({sign(*x),*(sign(*x,b.expected(k)) for k in b.POLICIES)}),5)
        bad=b.expected("norm4")
        bad["roles"]["post"]["program"]["spills"]=1
        with self.assertRaises(AssertionError):sign(*x,bad)


if __name__=="__main__": unittest.main()
