"""CPU-only invariants for the finite P800 PV controls and timing ledger."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESEARCH=ROOT/"research/pv_p800"
C=RESEARCH/"consumer_study"
sys.path[:0]=[str(C),str(RESEARCH),str(RESEARCH/"prefix_study")]
import common_engine as timeline
import fit_clock
import region_bank as region
import time_bank


class ConsumerSets(unittest.TestCase):
    def test_exhaustive_witnesses(self):
        # Two positions can have the same width. Keep the smallest maximum
        # risk over *all* simulated requests, not just the smallest mean.
        rng=np.random.default_rng(181)
        for length in (1,2):
            links=np.array([[0,0],[2,2],[130,130],[3,3],[3,6]])[:,:length]
            good=np.ones((4,5),dtype=bool)
            good[1,3]=False
            cost=rng.random((4,5,7*length))*.38
            cost[:,0]=0.
            count,items=region.minima(links,good,cost)
            check={}
            total=0
            for u in product(range(5),repeat=4):
                if not good[np.arange(4),u].all():
                    continue
                risk=cost[np.arange(4),u,:].sum(0).max()
                if risk<=1.:
                    total+=1
                    key=tuple((links[list(u)]&63).ravel())
                    check[key]=min(check.get(key,10.),risk)
            self.assertEqual(count,total)
            self.assertEqual(len(items),len(check))
            for plan,z in items:
                key=tuple((np.asarray(plan).T&63).ravel())
                self.assertAlmostEqual(check.pop(key),z)
            self.assertFalse(check)

    def test_joint_history(self):
        words=[0,region.word(1,4),region.word(21,4)]
        extra=[region.word(21,6),region.word(25,4)]
        tied=region.pairs(words,words+extra,"history")
        self.assertIn((words[-1],extra[0]),tied)
        self.assertIn((0,extra[-1]),tied)
        self.assertNotIn((0,extra[0]),tied)
        self.assertEqual(region.pairs(words,words+extra,"same"),list(zip(words,words)))
        selected=region.read(region.E/"consumer_bank.json")["tables"]
        self.assertGreater(region.conflicts(selected["current"])["overlap_disagreement"],0)
        self.assertEqual(region.conflicts(selected["history"])["overlap_disagreement"],0)
        self.assertEqual(selected["same"][:48],selected["same"][48:])

    def test_paired_and_unpaired_tasks(self):
        tasks=[i for j in range(256) for i in ((~j,) if j<224 else (2*j,2*j+1))]
        self.assertEqual(time_bank.consumer_counts(tasks),[[16,56]]*4)
        tasks[9]=tasks[0]
        with self.assertRaises(AssertionError):
            time_bank.consumer_counts(tasks)

    def test_real_task_mapping_and_harness_match(self):
        import ast
        from types import SimpleNamespace
        from consumer_waves import partition
        prod=ROOT/"src/lowbit_ops/backends/kunlun_p800/prefill/mixed_stripe_grid.py"
        ref=ROOT/"benchmarks/kunlun_p800/harness/check_mixed_stripes_k512.py"
        for module in (prod,ref):
            nodes=ast.parse(module.read_text(encoding="utf8")).body
            functions=[x for x in nodes if isinstance(x,ast.FunctionDef) and x.name in ("_key_tiles","_task_order")]
            self.assertEqual(len(functions),2)
            for x in functions:
                x.decorator_list=[]
            env={"torch":SimpleNamespace(tensor=lambda t,**kw:t,int32=0)}
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(module),"exec"),env)
            for slot in (96,144):
                ctx=8192*(slot//48+1)
                args=[None,ctx,224]+([512] if module==prod else [])
                self.assertEqual(env["_task_order"](*args),time_bank.reference_sequence(slot))
                groups=partition(slot)
                self.assertEqual(list(map(len,groups)),[384,128])
                self.assertEqual(set(groups[0])&set(groups[1]),set())

    def test_control_driver_staging(self):
        from tempfile import TemporaryDirectory
        import shutil
        import stage_lengths
        with TemporaryDirectory() as directory:
            root=Path(directory)
            work=root/"run"
            shared=work/"shared/backends/kunlun_p800"
            shared.mkdir(parents=True)
            shutil.copyfile(ROOT/"src/lowbit_ops/backends/kunlun_p800/portable_runtime.py",shared/"portable_runtime.py")
            bench=ROOT/"benchmarks/kunlun_p800/harness"
            worker=ROOT/"src/lowbit_ops/integrations/vllm/kunlun_p800"
            for src in (bench/"model_timeline.py",bench/"p800_portable_progress.py",
                        worker/"timeline_worker.py",worker/"p800_chunk_profile_worker.py"):
                shutil.copyfile(src,work/src.name)
            (work/"causal-contexts.json").write_text("[]")
            stats=region.read(region.E/"prefix_live_local.json")["formal"]
            (root/"case.json").write_text(json.dumps(dict(case="prefix-live-local")))
            (root/"fixed.json").write_text(json.dumps(dict(formal=stats)))
            (root/"plans.json").write_text(json.dumps({k:[[0]*4]*96 if k=="off" else
                region.read(C/"region_inputs.json")["active"] for k in timeline.ARMS}))
            key="length_consumer_unit"
            stage_lengths.stage(work,"portable",key)
            timeline.stage(work,key,root/"plans.json",0)
            self.assertIn("common_engine.measure",(work/key/"model_timeline.py").read_text())
            self.assertIn("set_consumer_arm",(work/key/"p800_chunk_profile_worker.py").read_text())
            self.assertNotIn("set_consumer_arm",(work/"p800_chunk_profile_worker.py").read_text())
            with self.assertRaises(AssertionError):
                timeline.stage(work,key,root/"plans.json",0)

    def test_joined_two_chunk_upper(self):
        from limits import joined,plans,signature
        rng=np.random.default_rng(233)
        a=[[0]*4,[2,0,0,0],[region.word(21,4),2,0,0]]
        b=[*a,[region.word(21,6),2,0,0],[2,0,region.word(25,4),0]]
        for mode in ("same","history"):
            sa=rng.random((len(a),3))
            sb=rng.random((len(b),3))
            left=plans(a,sa,np.ones(len(a),bool),mode)
            right=plans(b,sb,np.ones(len(b),bool),mode)
            from limits import split_gain
            ref=split_gain(np.array([sa[i]+sb[j] for i,x in enumerate(a) for j,y in enumerate(b)
                           if signature(x,mode)==signature(y,mode)]))
            np.testing.assert_allclose(joined(left,right),ref)

    def test_shared_inverse_abi(self):
        src=json.loads((C/"region_inputs.json").read_bytes())
        rows=src["active"]
        packed=timeline.pack(rows)
        self.assertEqual(len(packed),48)
        self.assertTrue(np.array_equal(packed,np.asarray(packed,dtype=np.float32)))
        for i,row in enumerate(rows):
            opts=[[0]*4,row] if any(row) else [row]
            words=time_bank.control_words(opts,packed[i%48],96+i)
            self.assertEqual(words[-1],packed[i%48])
            self.assertTrue(all(((w>>(12 if i>=48 else 0))&4095)==0 for w in words[0]))
        for invalid in (-1,1,True,4096,region.word(25,2)):
            rows[0][0]=invalid
            with self.assertRaises(AssertionError):
                timeline.pack(rows)

    def test_engine_order_balanced(self):
        entries=[timeline.sequence(i) for i in range(4)]
        for row in entries+list(zip(*entries)):
            self.assertEqual(set(row),set(timeline.ARMS))
        freq=Counter(pair for seq in entries for pair in zip(seq,seq[1:]))
        self.assertEqual(len(freq),12)
        self.assertEqual(set(freq.values()),{1})

    def test_free_selection_clock(self):
        for rounds in (5,9):
            for n in (1,2,16,17,18,62):
                seq=list(time_bank.schedule(99,n,rounds))
                for i in range(rounds):
                    single=[k for r,k in seq if r==i]
                    self.assertEqual(single[0],-1)
                    self.assertEqual(single[-1],-1)
                    self.assertEqual(sorted(k for k in single if k>=0),list(range(1,n)))
                ticks=[9000000-1000*max(0,k)+100*r for r,k in seq]
                out=fit_clock.decode(99,n,ticks,rounds)
                np.testing.assert_allclose(out,9.+np.arange(rounds)[:,None]*.0001-np.arange(n)*.001)
                with self.assertRaises(AssertionError):
                    fit_clock.decode(99,n,ticks[:-1],rounds)

    def test_all_widths_vs_cartesian_enumeration(self):
        from dense_intervals import maximum,options
        self.assertEqual(len(options(24)),301)
        self.assertEqual(len(options(37)),704)
        rng=np.random.default_rng(761)
        code=options(4)
        look=np.array(list(product(range(len(code)),repeat=4)))
        for _ in range(9):
            cost=rng.random((4,len(code),7))*.44
            good=rng.random(cost.shape[:2])>.17
            cost[:,0,:]=0.
            good[:,0]=True
            ok=((cost[np.arange(4),look].sum(1)<=1.).all(1)&good[np.arange(4),look].all(1))
            expected=(np.asarray(code)[look[ok]]&63).sum(1).max()
            size,indices=maximum(code,cost,good)
            self.assertEqual(size,expected)
            self.assertTrue(good[np.arange(4),indices].all())
            self.assertLessEqual(cost[np.arange(4),indices].sum(0).max(),1.)

    def test_bootstrap_respects_paired_timings(self):
        from engine_stats import bootstrap
        base=np.tile([4200.,4300.,4250.,4350.],6)
        fixed=bootstrap(.01*base,base,n=50)
        np.testing.assert_allclose(fixed["ci_ratio"],[.01,.01])
        self.assertEqual(fixed["ci_ms"],[42.75,42.75])

    def test_new_intervals_require_identifiable_clock_excess(self):
        from reach import residuals,necessary
        table=[[[0,0,0,0],[130,0,0,0],[3,0,0,0]],
               [[0,0,0,0],[0,10,0,0],[0,0,4,2]]]
        clocks=[[0.,.03,.05],[0.,.104,.06]]
        measured=residuals(table,clocks,[2,2])
        self.assertAlmostEqual(measured["before"],.006)
        self.assertAlmostEqual(measured["after"],.014)
        self.assertEqual([measured[k] for k in ("held","above","slots")],[2,1,1])
        for dx,dy in product([0.,.1],repeat=2):
            for x,y in product(range(3),repeat=2):
                n=[2,3][x-1] if x else 0
                m=[10,6][y-1] if y else 0
                actual=clocks[0][x]+dx+clocks[1][y]+dy
                cap=necessary(n+m,measured["after"],.5)
                self.assertLessEqual(actual,cap["with_no_excess"]+dx+dy+1.e-12)
                self.assertAlmostEqual(cap["required"],.5-cap["with_no_excess"])

    def test_cohorts_have_only_one_v_read_per_task(self):
        import traffic
        o=time_bank.reference_sequence(144)
        self.assertEqual([traffic.tasks(w) for w in (o[:192],o[192:])],[[0,48],[16,8]])
        entry=traffic.amounts(*traffic.tasks(o))
        self.assertEqual((entry["loads"],entry["groups"]),(72,1024))
        self.assertEqual(entry["bytes"]["source_v"],[72*640*160*2]*2)
        self.assertEqual(sum(b-a for a,b in entry["bytes"].values()),(8192*8-72*160*3)*640)

    def test_filling_384_never_repeats_the_first_panel(self):
        from paired_panel import paired,clustered
        initial={"done":True,"forced":False,"build":{"panel":96},
                 "rows":[[dict(input=f"{i:064x}",name=n) for n in timeline.sequence(i)] for i in range(96)]}
        self.assertEqual(len(timeline.exclude(initial)),96)
        initial["rows"][11][1]["input"]="f"*64
        with self.assertRaises(AssertionError):
            timeline.exclude(initial)
        self.assertEqual([timeline.pair_sequence(i)[0] for i in range(4)],["off","current","current","off"])
        ref=[np.full(96,4.),np.full(288,8.)]
        res=paired(ref,[.99*x for x in ref],100)
        np.testing.assert_allclose(res["ci_ms"],[.07,.07])
        np.testing.assert_allclose(res["ci_fraction"],[.01,.01])
        subjects={"a":("hotpot",1,0,1),"b":("hotpot",0,1,1),
                  "c":("squad",1,0,0),"d":("lookup",1,1,0)}
        intervals=clustered(subjects,dict(hotpot=[["a","b"]],squad=[["c"]],lookup=[["d"]]),20)
        np.testing.assert_allclose(intervals["pv"],[1/3]*2)
        np.testing.assert_allclose(intervals["model"],[.5]*2)
        np.testing.assert_allclose(intervals["fp"],[1/6]*2)

    def test_free_gain_is_chosen_once_per_head_per_input(self):
        from free_factors import minimum
        # A different method wins on each of two calibration inputs.
        # The optimistic decision is taken *after* whole-head normalization.
        cost=np.ones((48,10,3,4,2))
        cost[:,0,0,0,1]=.4
        cost[:,1,1,0,1]=.3
        cost[:,:,2,0,1]=0.
        selected=minimum(cost,(0,1))
        self.assertEqual(selected.shape,(48,10,1,4,2))
        np.testing.assert_array_equal(selected[0,:3,0,0,1],[.4,.3,1.])
        self.assertTrue((selected[:,:,:,1:]==1.).all())
        with self.assertRaises(AssertionError):
            minimum(cost,(1,1))
        cost[0,1,0,0,1]=np.nan
        with self.assertRaises(AssertionError):
            minimum(cost,(0,1))

    def test_no_false_gain_from_reading_a_different_arm(self):
        for i in range(8):
            a=timeline.sequence(i)
            self.assertEqual(set(a),set(timeline.ARMS))
            self.assertNotEqual(timeline.stamp(a),timeline.stamp(a[::-1]))
        self.assertEqual(timeline.stamp([(0,1)]),timeline.stamp([[0,1]]))
        with self.assertRaises(AssertionError):
            timeline.pack([[0]*4]*95)
        # Position 25 is available only with the longer history.
        rows=[[0]*4 for _ in range(96)]
        rows[48][1]=(24<<6)+2
        code=timeline.pack(rows)
        self.assertEqual(code[0][1],rows[48][1]<<12)
        rows[0][1]=rows[48][1]
        with self.assertRaises(AssertionError):
            timeline.pack(rows)

    def test_counterbalanced_equal_page_sequence(self):
        from same_pages import steps,patch
        from page_score import schedule
        from copy import deepcopy
        compile(patch((C/"common_engine.py").read_text(encoding="utf8")),"private_probe","exec")
        keys=[f"{j+1:064x}" for j in range(4)]
        mock=dict(done=True,rounds=1,forced=False,layout_audit=True,rows=[],aa=[],
                  warmups=[{"pages":k} for k in keys],timings=[1]*4,order=[])
        for n in range(96):
            groups=[[] for i in range(4)]
            mock["order"].append(list(steps(n)))
            for i,name in steps(n):
                groups[i].append(dict(name=name,index=4*n+i,pages=keys[i],input=f"x{4*n+i}"))
            for g in groups:
                mock["rows"].append(g[:2])
                if n<4:
                    mock["aa"].append(g[2:])
        schedule(mock)
        for field in ("pages","input","name","index"):
            c=deepcopy(mock)
            c["rows"][113][1][field]="mismatch"
            with self.assertRaises(AssertionError):
                schedule(c)
        mock["aa"][0][1]["pages"]=keys[2]
        with self.assertRaises(AssertionError):
            schedule(mock)

    def test_observed_four_request_driver_passes_only_token_ids(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from page_score import schedule
        import same_pages
        prompt=[1]*32768
        cases=((None,i,str(i),["domain",prompt,"gold"],str(i),0,0) for i in range(384))
        order=[f"{j+1:064x}" for j in range(4)]
        calls=[]
        def run(name,j,ids,case):
            self.assertIs(prompt,ids)
            self.assertEqual(case[2],str(j))
            page=order[len(calls)%4]
            calls.append(name)
            return dict(index=j,name=name,input=case[2],pages=page)
        packet=dict(build={"panel":384},forced=False,rounds=1,
                    warmups=[{"pages":k} for k in order],timings=[1]*4)
        with redirect_stdout(StringIO()):
            same_pages.measure(packet,run,cases,lambda *a:None,None)
        schedule(packet)
        self.assertEqual(Counter(calls),{"off":400,"current":400})

    def test_observer_restores_untouched_metadata_builder(self):
        import same_pages
        from types import SimpleNamespace
        class Device:
            def __getitem__(self,key):
                self.pages=list(range(key[1].stop))
                return self
            def cpu(self):
                return self
            def tolist(self):
                return self.pages
        def orig(n):
            return SimpleNamespace(num_prefill_tokens=8192 if n<257 else 0,
                                   max_kv_len=128*n,block_tables=Device())
        builder=SimpleNamespace(build=orig)
        group=SimpleNamespace(get_metadata_builder=lambda slot:builder)
        w=SimpleNamespace(model_runner=SimpleNamespace(attn_groups=[[group]]))
        same_pages.begin(w)
        for n in (64,128,192,256,257,257):
            self.assertEqual(builder.build(n).max_kv_len,128*n)
        self.assertEqual(len(same_pages.end(w)),64)
        self.assertIs(builder.build,orig)

    def test_abba_cancels_linear_drift_only(self):
        from starts import delta
        samples=[[v,v/2,v*2] for v in (10,14,16,16)]
        summary=delta(samples)
        self.assertEqual(summary[:3],[[4,2,8],[0,0,0],[2,1,4]])
        self.assertEqual(summary[3:],[[6,3,12],[2,1,4]])
        with self.assertRaises(AssertionError):
            delta(samples[:3])

    def test_only_cross_policy_logits_may_change(self):
        from copy import deepcopy
        from float_control import check_layouts
        page=[dict(slot=i,pages=257,page_order_sha256=f"{i+9:064x}") for i in range(4)]
        proof=dict(stock=[dict(**ids,logits=dict(rows=128,full_logits_sha256="c"*64))
                          for ids in page],
                   candidate=[dict(**ids,logits=dict(rows=128,max_relative_l2=0,different_logit_rows=0,
                                                     different_argmax_rows=[]),routes=dict(calls=192,checks=192))
                              for ids in page])
        x=dict(layout_proof=proof)
        alt=deepcopy(x)
        alt["layout_proof"]["stock"][0]["logits"]["full_logits_sha256"]="b"*64
        check_layouts(alt,x)
        bad=deepcopy(alt)
        for key in ("candidate","stock"):
            bad["layout_proof"][key][1]["page_order_sha256"]="f"*64
        with self.assertRaises(AssertionError):
            check_layouts(bad,x)
        alt["layout_proof"]["candidate"][2]["logits"]["different_logit_rows"]=1
        with self.assertRaises(AssertionError):
            check_layouts(alt,x)

    def test_baseline_has_identical_schedule(self):
        from replay_case import PLANS
        a,b=(PLANS[k] for k in ("prefix-live-local","prefix-live-local0"))
        self.assertEqual(a[0],b[0])
        self.assertEqual(a[1].replace("--policy 29 ","--policy 24 "),b[1])
        self.assertNotEqual(a[1],b[1])
        self.assertIn("--prefix-io 6",b[1])


if __name__=="__main__":
    unittest.main()
