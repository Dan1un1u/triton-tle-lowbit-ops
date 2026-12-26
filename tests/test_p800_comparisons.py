"""Check that a second control run cannot change the candidate or the task set."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]/"research"/"pv_p800"
with patch.object(sys,"path",[str(LAB),*sys.path]):
    import repeat_baselines as runs
    import guard_summary as gs
    from layout_report import compute as layout_audit
    import group_sensitivity as risks
    from dev_pair import check as compare_clipping


class ControlRuns(unittest.TestCase):
    def setUp(self):
        self.old=dict(board="a",version="v",n=9,mode="FULL_DECODE_ONLY",
                      request="q",source="run1")
        self.new=dict(self.old,source="run2",seconds=[[3.,1.,4.]]*9,
                      medians=dict(zip(runs.METRICS,[3.,1.,4.])))

    def test_median_same_board_fixed_trajectory_and_new_run(self):
        runs.check_fresh(self.old,self.new,"w8a8",fixed=True)
        for change in (dict(source="run1"),dict(board="b"),dict(version="v2"),dict(n=8),
                       dict(mode="eager"),dict(request="other"),dict(k640="custom"),
                       dict(seconds=[[2.,1.,3.]]*9),dict(seconds=self.new["seconds"][:-1])):
            with self.subTest(change=change),self.assertRaises(AssertionError):
                runs.check_fresh(self.old,dict(self.new,**change),"w8a8",fixed=True)

    def test_reusing_candidate_is_explicit(self):
        def item(key):
            return dict(formal=dict(self.new,source=key),
                        recipe=dict(board="a",case=key.split("_")[0]))
        base={k:item(k) for k in (*runs.FIXED,"probe")}
        interim={k:item(k+"_second") for k in runs.OFFICIAL}
        interim["bf16"]["formal"].update(medians=dict(zip(runs.METRICS,[6.,2.,8.])),
                                         seconds=[[6.,2.,8.]]*9)
        r=runs.compute(dict(evidence=base),dict(interim=interim),"probe")
        self.assertEqual(r["candidate_source"],"probe")
        self.assertEqual(r["measurements"]["initial"]["bf16"]["speedup"]["wall_s"],1.)
        self.assertEqual(r["measurements"]["interim"]["bf16"]["speedup"]["wall_s"],2.)

    def test_paired_request_and_budget(self):
        y=dict(board="a",version="v",pv_dispatch={"policy":29},k640="left")
        a=dict(sources=dict(bound=y,sat192=dict(y,k640="right")),
               observations=[dict(meta=dict(input_hash="1"))])
        b=copy.deepcopy(a)
        with patch.dict(compare_clipping.__globals__,summarize=lambda z,primary:list(primary)):
            self.assertEqual(compare_clipping(a,b),["bound","sat192"])
            for bad in (dict(board="other"),dict(pv_dispatch={"policy":32}),dict(k640="left")):
                c=copy.deepcopy(a)
                c["sources"]["sat192"].update(bad)
                with self.assertRaises(AssertionError):
                    compare_clipping(c,b)
            b["observations"][0]["meta"]["input_hash"]="2"
            with self.assertRaises(AssertionError):
                compare_clipping(a,b)

    def test_early_copy_includes_output_completion(self):
        data={}
        for slot in gs.SLOTS:
            rows={}
            for i,m in enumerate(gs.MODES):
                rows[m]=[[100.-i,3.,i*2.,103.+i] for _ in range(8)]
            data[str(slot)]=dict(source="a"*64,tiles=1,checks=True,samples_us=rows)
        block=dict(board="x",binary=gs.BINARY,matrix=False,loops=8,
                   columns=["until_flags","cpu_selection","final_wait","wall"],data=data)
        pair=dict(short=block,matrix=dict(block,matrix=True))
        self.assertEqual(gs.summarize(pair)["short"]["all"]["total"]["mean_us"],-3.)
        data["0"]["samples_us"]["early_event"][0][3]-=6
        with self.assertRaises(AssertionError):
            gs.summarize(pair)

    def test_shared_v_budget_and_free_permutations(self):
        import numpy as np
        counts=np.repeat([[2, 0, 1, 4]],8,axis=1)
        unsafe=np.zeros_like(counts,dtype=bool)
        unsafe[0,[0,6,28]]=True
        r=risks.pool_exposure(counts,unsafe)
        self.assertEqual(r["1"]["ideal"],8)
        self.assertEqual(r["2"]["ideal"],12)
        self.assertEqual(r["2"]["adjacent"],16)
        self.assertEqual(r["8"]["ideal"],48)
        self.assertEqual(r["32"]["ideal"],56)
        unsafe[0,10]=True
        with self.assertRaises(AssertionError):
            risks.pool_exposure(counts,unsafe)

    def test_page_groups_use_observed_order_and_unscored_suffix(self):
        labels="abdccdba"
        runs=[]
        for j,k in enumerate(labels):
            runs.append(dict(pages=k*64,logits=k*64,first="a"*64,tokens=k*64,
                             prefix=[128 if k==t else 12 for t in labels[:j]],
                             length=10,correct=False,counts={}))
        r=layout_audit([dict(runs=runs)])["strata"]
        self.assertEqual(r["same"]["pairs"],4)
        self.assertNotIn("4",r["same"]["lags"])
        self.assertEqual(r["same"]["matches"]["logits"],4)
        self.assertEqual(r["different"]["matches"]["graded"],24)
        self.assertEqual(r["different"]["matches"]["all_tokens"],0)
        runs[-1]["prefix"][0]=12
        with self.assertRaises(AssertionError):
            layout_audit([dict(runs=runs)])
