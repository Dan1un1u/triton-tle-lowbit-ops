import io
from contextlib import redirect_stderr,redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import development_runs as d
import launch


def arguments(trial,action,*extra):
    return [trial,action,"--workspace","path with spaces","--ref-src","base","--reference","control",
            "--gpu","renderD129","--cases","primary","--prefix","trial-","--print-only",*extra]


def args(*fields):
    return d.parse(arguments(*fields))


class Crossover(unittest.TestCase):
    def launches(self,*fields):
        cmds=list(d.plan(args(*fields)))
        for c in cmds:
            self.assertEqual(Path(c[2]).name,"launch.py")
            for forbidden in ("--panel","--issue-serving","--selection-lock","--value-audit","--standalone"):
                self.assertNotIn(forbidden,c)
        return [launch.parse(c[3:]) for c in cmds]

    def test_projection(self):
        capture,=self.launches("projection","capture")
        self.assertEqual(capture.out.name,"trial-capture")
        self.assertTrue(capture.trace_decode and capture.trace_post)
        a,b,dec,co=self.launches("projection","proof")
        self.assertEqual([k.rounds for k in (a,b,dec,co)],[23,23,57,56])
        self.assertTrue(all(k.inputs==capture.out/"moe-input" for k in (a,b,dec,co)))
        self.assertIn("offset5",a.extra)
        self.assertIn("only64",b.extra)
        self.assertIn("both4",b.extra)
        self.assertIn("--forward-product",co.extra)
        for j in (a,b):
            self.assertIn("guarded",j.extra)
            self.assertNotIn("--wave-budget",j.extra)
        v,=self.launches("projection","measure")
        self.assertEqual(v.op_proof,a.out)
        self.assertEqual(v.schedule_control,b.out)
        self.assertFalse(v.budget_grid)
        self.assertEqual((v.limit,v.packed_decode,v.arms,v.decode_pair),(16,164,["s296","p_duet+cross"],"rgt"))

    def test_capacity(self):
        for key,gate,down in (("M235","publish8","offset5"),("gate","both4","offset5"),
                              ("down","publish8","only64"),("M243","both4","only64")):
            a,b,c=self.launches("capacity","proof","--capacity-control",key,"--inputs","earlier")
            self.assertIn(gate,a.extra)
            self.assertIn(down,a.extra)
            self.assertIn("norm4-code3",a.extra)
            self.assertTrue(all(z.inputs==Path("earlier").resolve() for z in (a,b,c)))
            t,=self.launches("capacity","measure","--capacity-control",key)
            self.assertEqual(t.op_proof,a.out)
            self.assertTrue(t.budget_grid and t.audit_dev and t.telemetry)
            self.assertIsNone(t.schedule_control)

    def test_writes_keep_budget(self):
        for extras in ((),("--fixed-budget","joint4"),("--fixed-budget","norm4-code3")):
            first,second,dec,co=self.launches("stores","proof",*extras)
            self.assertIn("both4",first.extra)
            self.assertIn("only64",first.extra)
            self.assertEqual(second.extra.count("write_s"),2)
            for v in (first,second):
                self.assertEqual("--wave-budget" in v.extra,bool(extras))
                if extras:self.assertIn(extras[-1],v.extra)
            a,=self.launches("stores","measure",*extras)
            self.assertEqual((a.op_proof,a.schedule_control),(first.out,second.out))
            self.assertFalse(a.budget_grid)
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            args("capacity","proof","--fixed-budget","joint4")

    def test_collect_has_no_model_process(self):
        for name,count in (("projection",7),("capacity",6)):
            a,b=d.plan(args(name,"collect"))
            self.assertEqual(len(a),count)
            self.assertEqual([Path(v[2]).name for v in (a,b)],["grid_review.py","tally.py"])
            self.assertEqual([Path(v[-1]).name for v in (a,b)],["trial-.json","trial-nat.json"])

    def test_never_accept_holdout(self):
        for item in (("projection","measure","--panel","other"),("projection","measure","--capacity-control","M235"),
                     ("capacity","capture","--inputs","old")):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):args(*item)
        with self.assertRaises(ValueError):
            list(d.plan(args("projection","proof","--prefix","../overlap")))

    def test_no_effects(self):
        for kind in d.TRIALS:
            for stage in ("capture","proof","measure","collect"):
                with redirect_stdout(io.StringIO()),patch("sys.argv",["script",*arguments(kind,stage)]),patch(
                        "subprocess.run") as runner:
                    d.main()
                    runner.assert_not_called()


if __name__=="__main__":unittest.main()
