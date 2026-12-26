"""The same dynamic P target must reach the compiler and the PyTorch oracle."""
from contextlib import redirect_stderr,redirect_stdout
import io
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/"research/pv_p800"
SRC=ROOT/"src/lowbit_ops/backends/kunlun_p800"


class PeakTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys,"path",[str(LAB),*sys.path]):
            import select_plan, saturate_sources, replay_case
            self.select=select_plan
            self.source=saturate_sources
            self.base=replay_case.PLANS["bound"][1].split()
        group=TemporaryDirectory()
        self.addCleanup(group.cleanup)
        self.root=Path(group.name)
        self.header=self.root/"p800_pv_config.hpp"
        shutil.copyfile(SRC/"native"/self.header.name,self.header)
        self.module=self.root/"pv_features.py"
        shutil.copyfile(SRC/"prefill"/self.module.name,self.module)

    def apply(self,flags):
        with patch.object(self.select,"SOURCE",self.root), patch.object(
                sys,"argv",["select_plan.py",*flags]),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            self.select.main()
        return runpy.run_path(str(self.module))["P_TARGET"]

    def test_default_and_variants(self):
        self.assertEqual(self.apply(self.base),127.)
        base=self.header.read_text()
        for k in (127,160,192,254):
            self.assertEqual(self.apply(self.base+["--p-target",str(k)]),k)
            self.assertEqual(self.header.read_text(),base.replace("PV_P_TARGET 127.f",f"PV_P_TARGET {k}.f"))
        self.assertEqual(self.apply(self.base),127.)

    def test_incompatible_config_not_written(self):
        initial=self.header.read_bytes()
        for opts in (["fp","--p-target","192"],self.base+["--p-target","191"]):
            with self.assertRaises(SystemExit):
                self.apply(opts)
            self.assertEqual(self.header.read_bytes(),initial)

    def test_pair_output_lifetime(self):
        with patch.object(sys,"path",[str(LAB),*sys.path]):
            from drain_sources import variant, SPLIT, WAIT, DRAIN, SCRATCH, ALIAS
        code=(SRC/"native/p800_history_640_depth3.xpu").read_text()
        for i,mode in enumerate(("ordinary","alias","stream")):
            self.apply(self.base+["--drain",mode])
            self.assertIn(f"#define PV_DRAIN {i}\n",self.header.read_text())
            solo,pair=variant(code,mode).split(SPLIT)
            self.assertEqual(solo,code.split(SPLIT)[0])
            self.assertIn(SCRATCH if i==0 else ALIAS,pair)
            self.assertIn(DRAIN if i==2 else WAIT,pair)
        with self.assertRaises(SystemExit):
            self.apply(["fp","--drain","stream"])
        with self.assertRaises(SystemExit):
            self.apply(self.base+["--drain","alias","--mac-lead","2"])

    def test_refit_budget_is_tied_to_the_encoding(self):
        flags=self.base[:]
        flags[flags.index("--policy")+1]="32"
        for k in (127,160,254):
            with self.assertRaises(SystemExit):
                self.apply(flags+["--p-target",str(k)])
        self.assertEqual(self.apply(flags+["--p-target","192"]),192.)
        f=runpy.run_path(str(self.module))
        self.assertEqual(f["POLICY"],32)
        self.assertIn(f["POLICY"], f["TARGET_POLICIES"])
        self.assertEqual(self.select.TARGET_POLICIES,f["TARGET_POLICIES"])
        self.assertTrue(f["TARGETED"] and f["MERGE"])
        total=0
        with patch.object(sys,"path",[str(SRC/"prefill"),*sys.path]):
            for ctx in (24576,32768):
                for i in range(48):
                    plan=f["intervals"](i,ctx)
                    self.assertEqual(len(plan),4)
                    self.assertTrue(all(lo>=1 and lo+n<=(ctx-8192)//640 for lo,n in plan))
                    n=sum(pair[1] for pair in plan)
                    self.assertTrue(n==0 or n>2)
                    total+=n
        self.assertEqual(total,1220)

    def test_same_literal_in_both_paths(self):
        src=(SRC/"native/p800_history_640_depth3.xpu").read_text()
        self.assertEqual(src.count("PV_P_TARGET"),2)
        val=self.source.transform(src,192)
        self.assertEqual(val,src.replace("PV_P_TARGET","192.f"))
        with self.assertRaises(ValueError):
            self.source.transform(val,160)


if __name__=="__main__":
    unittest.main()
