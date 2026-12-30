from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
import unittest
import ffn_grid_compare as grid
import grid_review as review
from test_issue_controls import variant,data


def lab(op):
    times=dict(median_us={"p_issue":2,"p_duet":1})
    tests=[dict(site=int(i),norm_boundary=dict(exact=True),from_logits=times,**v)
           for i,v in op["site_checks"].items()]
    tests.sort(key=lambda t:t["site"])
    return dict(op,contracts={"ffn":"test"},ref="R",device="hcu",index=op["fixture"],norm="checked",
                verified=True,arms=list(op["binaries"]),tests=tests)


def plan(fields):
    x,y=lab(data("m215op-op")),lab(variant())
    c=grid.control(x,y,"b"*64)
    c["changed"]=fields
    base={"p_duet+cross":deepcopy(x["binaries"]["p_duet"])}
    for k in grid.FIELDS:
        c["binaries"][grid.ARM][k]=dict(sha256="b"*64 if k in fields else "a"*64)
        base[grid.ARM][k]=dict(sha256="a"*64)
    return dict(task="natural",audit_dev=True,arms=["s296",grid.ARM],pool_pairs=1,packed_decode=164,
                decode_pair="rgt",comparison=c,proof=dict(sha256="a"*64,binaries=base))


class TestGrid(unittest.TestCase):
    def test_proof_boundary(self):
        x,y=lab(data("m215op-op")),lab(variant())
        self.assertEqual(grid.control(x,y,"b"*64)["changed"],["gate"])
        with self.assertRaises(AssertionError): grid.control(x,x,"b"*64)
        for key in ("study","bus","index","libraries","norm","contracts"):
            with self.assertRaises(AssertionError): grid.control(x,dict(y,**{key:None}),"b"*64)
        y["tests"][2]["checks"]["p_duet"]["exact"]=False
        with self.assertRaises(AssertionError): grid.control(x,y,"b"*64)

    def test_cli(self):
        import launch
        args=("--gpu card --ref-src ref --root parent --out new --cases dev --op-proof first "
              "--decode-proof decoder --compact-proof fused --arms s296 p_duet+cross --packed-decode 164 "
              "--telemetry --decode-pair rgt --audit-dev --limit 16 --schedule-control other").split()
        self.assertEqual(launch.parse(args+["natural"]).schedule_control,Path("other"))
        for v in (["fixed"],["--value-audit","natural"],["--issue-serving","natural"],
                  ["--limit","384","natural"],["--candidate-first","natural"]):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                launch.parse(args+v)

    def test_admission(self):
        p=plan(["down"])
        self.assertEqual(grid.allowed(p),(0,2))
        for k in ("panel","issue_serving","standalone","value_audit","device_crossover"):
            with self.assertRaises(AssertionError): grid.allowed(dict(p,**{k:True}))
        with self.assertRaises(AssertionError): grid.recipe(p,1)
        self.assertEqual(grid.recipe(p,2)["proof"]["binaries"][grid.ARM]["gate"]["sha256"],"a"*64)
        self.assertEqual(grid.recipe(p,2)["proof"]["binaries"][grid.ARM]["down"]["sha256"],"b"*64)
        self.assertEqual(grid.target(p,True)[1],Path("comparison"))
        self.assertEqual(grid.target(p,False)[1],Path("."))

    def test_balance(self):
        for fields in (["gate"],["down"],["gate","down"],["encode"]):
            m=grid.masks(fields)
            n=len(m)
            adj=Counter()
            for i in range(16):
                s=grid.sequence(i,m)
                self.assertEqual(s,s[::-1])
                self.assertEqual(set(s[:n]),set(m))
                adj.update(zip(s[:n-1],s[1:n]))
            self.assertEqual(dict(adj),{(j,k):16//n for j in m for k in m if j!=k})

    def test_orthogonal_contrasts(self):
        p=plan(["gate","down"])
        m=grid.allowed(p)
        def row(i,z,path=None):
            elapsed=(2000-3*(z&1)-2*(z>>1)+1*(z==3)+i)/1000
            return dict(prompt=i,policy=z,file=path,encoder="a"*64,calls=192,replays=127,
                        graph=dict(slot=1,mode="rgt",proof="id"),
                        prefill_s=elapsed,decode_s=.9,wall_s=elapsed+.91,
                        gate=("b" if z&1 else "a")*64,down=("b" if z&2 else "a")*64)
        r=dict(untimed=[row(0,z) for z in m],first="a"*64,second="b"*64,
               rows=[row(i,z) for i in range(16) for z in grid.sequence(i,m)],
               traces=[row(i,z,f"ffn-grid-{z}-dev{i}.trace.json") for i in range(3)
                       for z in grid.sequence(i,m)[:4]],
               matched=144,graph_id="id",policies=list(m),diagnostic=True,verified=True)
        stats=review.stats(review.validate(p,"id",r),80)
        self.assertAlmostEqual(stats["prefill_s"]["effects"]["total"]["saved_ms"],4)
        self.assertAlmostEqual(stats["prefill_s"]["effects"]["interaction"]["saved_ms"],-1)
        self.assertAlmostEqual(stats["decode_s"]["effects"]["down"]["saved_ms"],0)
        for key,value in (("gate","x"*64),("down","x"*64),("encoder","x"*64),("calls",191),("replays",126),("prompt",22)):
            broken=deepcopy(r)
            broken["rows"][95][key]=value
            with self.assertRaises(AssertionError): review.validate(p,"id",broken)


class Libraries(unittest.TestCase):
    def test_decode_join(self):
        a=dict(libraries=dict(ffn_route="1",ffn_top8="2"),bus=7,index="input")
        d=dict(libraries=dict(ffn_rank="3",ffn_tail="4"),bus=7,index="input",
               compact=dict(gate=13,mode=164,library="5"))
        plan=dict(decode_checked=d,proof=dict(libraries={**a["libraries"],**d["libraries"],"ffn_product":"5"}))
        self.assertEqual(review.libraries(plan,a),plan["proof"]["libraries"])
        for key in [*plan["proof"]["libraries"],"unknown"]:
            altered=deepcopy(plan)
            altered["proof"]["libraries"][key]="bad"
            with self.assertRaises(AssertionError):review.libraries(altered,a)
        for key in ("gate","mode","library"):
            altered=deepcopy(plan)
            altered["decode_checked"]["compact"][key]=0
            with self.assertRaises(AssertionError):review.libraries(altered,a)
        with self.assertRaises(AssertionError):review.libraries(plan,dict(a,index="mixed"))


if __name__=="__main__": unittest.main()
