"""CPU checks for the paired tail lifetime and the blinded timing comparison."""
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"
with patch.object(sys,"path",[str(ROOT/"research/pv_p800"),*sys.path]):
    import drain_sources as emit
    from drain_split import split_variant
    from drain_clock import generate
    from drain_score import compute
    from fit_saturated import longest


class DrainStudy(unittest.TestCase):
    def setUp(self):
        self.src=(NATIVE/"p800_history_640_depth3.xpu").read_text()

    def test_controls_change_only_pair_epilogue(self):
        solo,paired=self.src.split(emit.SPLIT)
        first=emit.variant(self.src,"ordinary").split(emit.SPLIT)[1]
        alias=emit.variant(self.src,"alias").split(emit.SPLIT)[1]
        stream=emit.variant(self.src,"stream").split(emit.SPLIT)[1]
        self.assertIn(emit.ALIAS,paired)
        self.assertEqual(first.replace(emit.SCRATCH,emit.ALIAS),alias)
        self.assertEqual(alias.replace(emit.WAIT,emit.DRAIN),stream)
        for mode in ("ordinary","alias","stream"):
            trial=emit.variant(self.src,mode)
            observed=generate(trial)
            self.assertEqual(solo,observed.split(emit.SPLIT)[0])
            self.assertNotIn("p800_pv_drain_clock",trial)
            self.assertEqual(observed.count("void p800_pv_drain_clock("),1)
        for mode in ("pipe","split"):
            alternative=split_variant(self.src,mode)
            self.assertEqual(solo,alternative.split(emit.SPLIT)[0])
            self.assertIn("v_sram+2*pv_numerator_bytes<=pv_numerator",alternative)

    def test_double_buffer_credit_protocol_has_no_deadlock(self):
        # Enumerate all possible interleavings of the output transpose and
        # writeback roles after each new PV completion. Independent FIFO signals.
        seen=set()
        pending=[(0,0,0)]
        while pending:
            p,t,w=pending.pop()
            if (p,t,w) in seen:
                continue
            seen.add((p,t,w))
            self.assertTrue(0<=w<=t<=p<=8 and t-w<=2)
            if w==8:
                continue
            moves=[]
            if p<8:
                moves.append((p+1,t,w))
            if t<p and t-w<2:
                self.assertNotIn(t%2,[slot%2 for slot in range(w,t)])
                moves.append((p,t+1,w))
            if w<t:
                moves.append((p,t,w+1))
            self.assertTrue(moves)
            pending.extend(moves)
        self.assertIn((8,8,8),seen)

    def test_saturation_fit_prefers_lower_worst_energy(self):
        charge=np.zeros((4,3,2))
        charge[:,1:,0]=[.35,.19]
        charge[:,1:,1]=[.17,.18]
        rows=np.full((2,4),1024)
        n,selected,risk=longest(charge,charge,rows,[0,4,4])
        self.assertEqual((n,selected),(16,(2,2,2,2)))
        self.assertLess(abs(risk-.76),.00025)
        rows[1,0]=32
        self.assertEqual(longest(charge,charge,rows,[0,4,4])[:2],(12,(0,2,2,2)))

    def test_additive_independent_treatment(self):
        # 10 ms of PV saving, 20 ms of drain saving and 1 ms interaction.
        records=[dict(domain="x",arms=[
            dict(seconds=[4.-ms/1000,2.,6.-ms/1000],correct=True,digest=str(i%2),
                 repairs=[0,1,2,3],targeted=8) for i,ms in enumerate((0,10,20,31))])]*96
        x=compute(records)
        self.assertEqual(x["matches"]["old_int-stream_int"]["identical_tokens"],96)
        self.assertAlmostEqual(x["effects"]["interaction"]["prefill_s"]["mean_ms"],1.)
        self.assertAlmostEqual(x["effects"]["stream_after_pv"]["wall_s"]["median_ms"],21.)


if __name__=="__main__":
    unittest.main()
