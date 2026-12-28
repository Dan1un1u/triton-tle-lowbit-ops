from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/"research/pv_p800/prefix_study"
sys.path.insert(0,str(LAB))
import length_driver as d
import score_lengths as score
import stage_lengths as stage
from prefix_tiles import prepare,WIDTHS
import prefix_inputs as panels
from prefix_flow import specialize, VARIANTS
import json


class PrefixDriver(unittest.TestCase):
    def test_capped_answer_latency_is_not_an_extra_step(self):
        from answer_depth import components
        ref=[128,None,list(range(60,60+256,2))]
        new=[128,None,list(range(40,40+384,3))]
        self.assertEqual(components(ref,new),[20,-127,-107,0,-107])
        ref[0]=6
        new[0]=9
        self.assertEqual(components(ref,new),[20,-6,14,-9,5])
        self.assertEqual(components(new,ref),[-20,6,-14,9,-5])
        ref[0]=0
        self.assertEqual(components(ref,new),[20,0,20,-27,-7])

    def test_lead_witness_returns_free_page_order(self):
        from lead_guard import WITNESS
        self.assertEqual(WITNESS[:3],tuple(n for _,n in d.schedule(1))[:3])
        # 260 blocks, one reserved. Consecutive 8K requests to this
        # allocator do not start on the same pages.
        start=list(range(1,260))
        self.assertNotEqual(start[:65],start[65:130])
        queue=start[:]
        for ctx in WITNESS:
            pages=ctx//128+1
            queue=queue[pages:]+queue[:pages][::-1]
        self.assertEqual(start,queue)

    def test_lead_staging_and_balance(self):
        from lead_guard import transform,order,CONTEXTS
        from collections import Counter
        a=ROOT/"src/lowbit_ops/backends/kunlun_p800"
        files=(a/"portable_runtime.py",a/"prefill_scale_guard.py",a/"prefill/compact_live.py",a/"prefill/compact_full.py")
        out=transform(*(f.read_text(encoding="utf8") for f in files))
        for path,code in zip(files,out):
            compile(code,str(path),"exec")
        self.assertLess(out[0].index("lead_guard.Lead"),out[0].index("if not finite:"))
        self.assertIn("lead.take(",out[-1])
        for ctx in CONTEXTS:
            table=[[m for i,n,m in order(8) if n==ctx and i==r] for r in range(8)]
            self.assertTrue(all(sorted(t)==list(range(4)) for t in table))
            self.assertTrue(all(sorted(t)==2*[0]+2*[1]+2*[2]+2*[3] for t in zip(*table)))
            pairs=Counter((a,b) for row in table for a,b in zip(row,row[1:]))
            self.assertEqual(sorted(pairs.values()),[2]*12)

    def test_guard_issue_does_not_consume_unchecked_cohort(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import lead_guard
        from lead_guard import Lead,wait_guard
        us=[]
        class Values:
            def size(self,dim):
                self.valid=dim==1
                return 8192
        layer="x"
        plan=(lambda:us.append("executed"),None,None)
        def build(*args,**kwargs):
            self.assertTrue(kwargs["sample_only"] and kwargs["compact_plan"])
            us.append("assembled")
            return plan
        modules={
            "compact_live":SimpleNamespace(USE_SPLIT_WRITEBACK=True,OVERLAP_WRITEBACK_CONTEXTS=()),
            "compact_full":SimpleNamespace(pairing=lambda *a:None,prepare_cohort=build),
            "pv_features":SimpleNamespace(recent_layer=lambda *a:False)}
        mask=SimpleNamespace(item=lambda:us.append("item") or 0)
        host=SimpleNamespace(copy_=lambda *a,**kw:us.append("copy"),item=mask.item)
        event=SimpleNamespace(record=lambda:us.append("record"),synchronize=lambda:us.append("ready"))
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kw:event),
                              empty_like=lambda *a,**kw:host)
        args=(None,Values(),None,None,None)
        with patch.dict(sys.modules,modules):
            try:
                lead_guard.switch(3)
                spec=Lead(*args,layer)
                self.assertEqual(wait_guard(mask,spec,torch),0)
                self.assertEqual(us,["copy","record","assembled","ready","item"])
                self.assertEqual(lead_guard.switch(2),dict(mode=3,issued=1,used=0))
                us.clear()
                lead=Lead(*args,layer)
                self.assertEqual(wait_guard(mask,lead,torch),0)
                self.assertEqual(us,["assembled","item"])
                with self.assertRaises(AssertionError):
                    lead.take(None,Values(),None,None,None,True,False,False,layer,None)
                self.assertIs(lead.take(*args,True,False,False,layer,None),plan)
                with self.assertRaises(AssertionError):
                    lead.take(*args,True,False,False,layer,None)
            finally:
                lead_guard.switch(0)

    def test_io_events_cover_every_layer_with_unmodified_intervals(self):
        from compare_profile import input_aliases
        names=("encode_cached_prefill_o_vector","_regroup")
        events=[[i*10,5,names[i%2],i*10+5] for i in range(96)]
        out,values=input_aliases({"events":events},1)
        self.assertEqual(values,{k:[5]*48 for k in names})
        self.assertEqual(events[0][2],names[0])
        self.assertEqual(out["events"][0],[0,5,"encode_prefill_o_vector",5])
        with self.assertRaises(AssertionError):
            input_aliases({"events":events[1:]},1)
        with self.assertRaises(AssertionError):
            input_aliases({"events":events},3)
        input_aliases({"events":events[::2]},4)

    def test_first_pv_coverage(self):
        from prefix_policy import verify,ROUTES,INDICES
        raw=dict(backend="cpu_i8_i8_i32",tiles=384,banks=8,done=True,layers={})
        for i in INDICES:
            raw["layers"][str(i)]=dict(ctx=8192*(1+i//48),values=32*8192*128,visible=30,fractional=20,
                reference_l2=.0005,restored_rows=10,variants={k:dict(exposure=20,nonpositive=0,
                delta_l2=.014,worst_head_l2=.08) for k in ROUTES})
        verify(raw,full=True)
        raw["layers"]["2"]["variants"]["row_joint"]["exposure"]=17
        with self.assertRaises(AssertionError):
            verify(raw,full=True)

    def test_io_only_emits_the_selected_layouts(self):
        self.assertEqual(score.move_counts("prefix-live-io",1),[48,48,48])
        self.assertEqual(score.move_counts("prefix-live-local",1),[0,48,48])
        self.assertEqual(score.move_counts("prefix-live-local",4),[0,96,192])
        with self.assertRaises(AssertionError):
            score.move_counts("prefix-live-wide",1)

    def test_length_qa_timing_is_outside_each_worker(self):
        import timed_qa
        doc=dict(arm="bf16",done=True,mode="FULL_DECODE_ONLY",elapsed_s=500.,preheat_s=50.,
                 results=[{"wall_s":2.5} for _ in range(192)])
        data=json.dumps(doc).encode()
        self.assertEqual(timed_qa.audit(data,560.)["setup_teardown_s"],10.)
        with self.assertRaises(AssertionError):
            timed_qa.audit(data,545.)
        doc["results"].pop()
        with self.assertRaises(AssertionError):
            timed_qa.audit(json.dumps(doc).encode(),560.)

    def test_official_attention_needs_an_actual_bf16_launch(self):
        from vendor_layers import phase
        names=("infer_rotary","strided_slice_copy2d","infer_reshape_and_cache",
               "flash_attention_context_two_loop_q_sdnnI9xbfloat16","projection")*48
        events=[[i*3,2,n,"kernel"] for i,n in enumerate(names)]
        frame={"events":events,"period_us":3*len(events)}
        self.assertEqual(phase(frame)["layer_us"],[[2,2,0,2]]*48)
        events[3][2]="flash_attention_context_two_loop_q_sdnnI7float16"
        with self.assertRaises(AssertionError):
            phase(frame)
        events[3][2]=names[3]
        events[5][0]=events[4][0]
        with self.assertRaises(AssertionError):
            phase(frame)

    def test_short_cluster_dispatches_all_rows(self):
        from prefix_stride import counts,patch,CASES,desc,formula
        from prefix_ring import key_counts
        src=ROOT/"src/lowbit_ops/backends/kunlun_p800/native/p800_critical_early_kv.xpu"
        orig=specialize(src.read_text(),"qom")
        self.assertEqual(desc(),[formula(i) for i in range(512)])
        for w,static in CASES.values():
            out=patch(orig,w,static)
            self.assertIn("position+="+str(w),out)
            self.assertIn("position/"+str(w)+"+first",out)
            self.assertEqual(("GM2LM(task_order" in out),not static)
            for ctx in (8192,16384):
                self.assertEqual(counts(ctx,w)["tiles"],key_counts(ctx)["tiles"])

    def test_short_ring_lifetimes(self):
        from prefix_ring import CONFIGS,key_counts,vary
        n=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"
        base=specialize((n/"p800_critical_early_kv.xpu").read_text(),"qom")
        import re
        events=r"bank_(wait|signal)<Base>\(([^)]+)\)"
        for score,p,compact in CONFIGS.values():
            variant=vary(base,score,p,compact)
            self.assertEqual(re.findall(events,base),re.findall(events,variant))
            self.assertEqual(variant.count("key_steps+key*packed_bank"),1-int(compact))
            self.assertEqual(variant.count("key_steps+key),keys*sizeof(uint16_t)"),int(compact))
            self.assertIn("score_buffer+score_slots*packed_pitch<=factor_acc",variant)
        for ctx in (8192,16384):
            counts=key_counts(ctx)
            tiles=sum((end+383)//384*4 for end in range(ctx-8192+64,ctx+1,64))
            self.assertEqual(counts["tiles"],tiles)
            self.assertEqual(counts["compact_bytes"]*64,counts["expanded_bytes"])
        self.assertRaises(AssertionError,vary,base,5,3,False)

    def test_prefix_moves_audited_per_block(self):
        import width_compare as wc
        for ctx in (8192,32768):
            b=ctx//8192
            for mask in range(8):
                calls=wc.io_calls(ctx,mask)
                self.assertEqual(calls,dict(scale=48*min(b,2) if mask&1 else 0,
                                            regroup=48*min(b,2) if mask&2 else 0,
                                            encode=48*b if mask&4 else 0))
        self.assertRaises(AssertionError,wc.io_calls,8192,8)

    def test_prefix_io_preset_does_not_modify_base(self):
        import shutil
        import subprocess
        import runpy
        repo=ROOT/"src/lowbit_ops/backends/kunlun_p800"
        plans=runpy.run_path(str(LAB.parent/"replay_case.py"))["PLANS"]
        rev,flags=plans["prefix-live-io"]
        self.assertEqual(len(rev),40)
        self.assertEqual(flags,plans["prefix-live-wide"][1]+" --prefix-io 7")
        with TemporaryDirectory() as t:
            scratch=Path(t)
            target=scratch/repo.relative_to(ROOT)
            shutil.copytree(repo,target)
            dest=scratch/"research/pv_p800"
            dest.mkdir(parents=True)
            shutil.copytree(LAB,dest/LAB.name)
            shutil.copyfile(LAB.parent/"select_plan.py",dest/"select_plan.py")
            p=subprocess.run([sys.executable,"-B",str(dest/"select_plan.py"),*flags.split()],
                             capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            for folder,tag in ((target,7),(repo,0)):
                header=folder/"native/p800_pv_config.hpp"
                self.assertIn(f"#define PV_PREFIX_IO {tag}",header.read_text().splitlines())
            self.assertIn("order[(8 if vector else 64,)]",(target/"prefill/cohort_buckets.py").read_text())

    def test_local_remap_covers_token_major_once(self):
        # Recompute with an independent head -> token traversal.
        import numpy as np
        q=np.arange(32*8192).reshape(4,8,16,8,64)
        i=q.transpose(2,0,3,1,4).reshape(512,512)
        expected=i%8192*32+i//8192
        reg=np.arange(512)[:,None]
        pos=np.arange(512)[None,:]
        start=(((reg>>5)*8+(reg&7))*64)*32+((reg>>3)&3)*8
        actual=start+((pos&63)<<5)+(pos>>6)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(np.sort(actual.reshape(-1)),np.arange(262144))
        np.testing.assert_array_equal(np.broadcast_to((pos&63)+1,i.shape),i%64+1)

    def test_screen_keeps_task_and_length_pairs(self):
        from panel_budget import diagnostics
        meta=[[i,task,str(i),n] for i,task in enumerate(["hotpot"]*192+["squad"]*96+["lookup"]*96) for n in d.CONTEXTS]
        measure={k:dict(samples=[[int(k=="candidate" and r[1]=="lookup")] for r in meta])
                 for k in ("candidate","w8a8")}
        values={k:{str(n):dict(macro=(1/3 if k=="candidate" else 0)) for n in d.CONTEXTS}
                for k in measure}
        stored=dict(meta=meta,measure=measure,results=values)
        check=diagnostics(stored,"candidate",100)
        for r in check["observed"].values():
            self.assertAlmostEqual(r["target_pp"],100/3)
            self.assertTrue(all(a["within_1pp"]==1 for a in r["subsets"].values()))
        meta[0][3]=d.CONTEXTS[-1]
        with self.assertRaises(AssertionError):
            diagnostics(stored,"candidate",100)

    def test_answer_timing_first_eos_and_cap(self):
        from answer_timing import validate_time,eos
        t=[.2+j*.01 for j in range(128)]
        row=dict(token_curve=t,prefill_s=t[0],decode_s=t[-1]-t[0],wall_s=t[-1]+.01)
        us=validate_time(row)
        self.assertEqual(eos((0,None,us)),200000)
        self.assertEqual(eos((1,None,us)),210000)
        self.assertEqual(eos((127,None,us)),1470000)
        self.assertEqual(eos((128,None,us)),1470000)
        with self.assertRaises(AssertionError):
            validate_time(dict(row,token_curve=t[1:]))
        with self.assertRaises(AssertionError):
            validate_time(dict(row,decode_s=1.))
        with self.assertRaises(AssertionError):
            validate_time(dict(row,token_curve=t[:66]+t[65:66]+t[67:]))

    def test_short_answers_vs_crossing(self):
        import answer_timing as t
        tasks=["hotpot"]*48+["squad"]*24+["lookup"]*24
        metadata=[[i,k,str(i),t.CONTEXTS[(i+j)%4]] for i,k in enumerate(tasks) for j in (0,1,3,2)]
        assert len(metadata)==384
        samples=[(0,0,5,"1"*64,.8,1.1,1.91)]*384
        original=dict(meta=metadata,measure={k:dict(samples=samples) for k in t.ARMS})
        # The candidate starts 50 ms behind, recovers 1 ms per decode
        # step, and outputs EOS after only five answer tokens.
        clocks={k:[1_000_000+i*10_000 for i in range(128)] for k in t.ARMS}
        clocks[t.SELF]=[1_050_000+i*9_000 for i in range(128)]
        doc=dict(arms={k:dict(digest="a"*64,examples=[(5,"1"*64,x)]*384) for k,x in clocks.items()},
                 aligned=list(range(384)))
        out=t.summarize(doc,original)
        for v in out.values():
            self.assertEqual(v["w8a8"]["sustained_token"],52)
            self.assertEqual(v["w8a8"]["median_gain_ms"],-45.)
            self.assertEqual(v["w8a8"]["matched_wins"],0)
            self.assertEqual(v["w8a8"]["progress"][-1],77.)
        doc["aligned"][-1]=0
        with self.assertRaises(AssertionError):
            t.summarize(doc,original)

    def test_observe_completion_times(self):
        from token_curve import earliest, instrument
        self.assertIsNone(earliest([-1,2,-1]))
        self.assertEqual(earliest([-2,1,0,2]),4)
        self.assertEqual(earliest([1,2,1,3]),1)
        home=ROOT/"benchmarks/kunlun_p800/harness"
        for p in (home,home/"official"):
            code=instrument((p/"p800_portable_progress.py").read_text(encoding="utf8"))
            compile(code,str(p),"exec")
            self.assertIn("del processor.process_outputs",code)
            self.assertIn("arrivals[0]==metrics.first_token_ts",code)
            self.assertIn("arrivals[-1]==metrics.last_token_ts",code)
            self.assertEqual(code.count("token_curve=times"),1)
            with self.assertRaises((AssertionError,ValueError)):
                instrument(code)

    def test_fresh_card_uses_own_controls(self):
        # Archive provenance may be from a different board. A fresh run
        # needs to agree with its own provenance, and across all its arms.
        with TemporaryDirectory() as private:
            root=Path(private)
            for key in ("bf16","w8a8","early-flags","prefix-live-wide"):
                folder=root/key
                folder.mkdir()
                record=dict(case=key,board="first")
                (folder/"case.json").write_text(json.dumps(record))
                baseline=dict(n=9,board="first")
                if key.startswith("prefix-"):
                    baseline["sampler_sha"]="a"*64
                (folder/"fixed.json").write_text(json.dumps(dict(formal=baseline)))
            arms=["bf16","w8a8","early-flags","prefix-live-wide"]
            valid=score.controls(root,arms)
            self.assertEqual(set(valid),set(arms))
            for k,v in (("case","incorrect"),("board","second")):
                (folder/"case.json").write_text(json.dumps({**record,k:v}))
                with self.assertRaises(AssertionError):
                    score.controls(root,arms)
            (folder/"case.json").write_text(json.dumps(record))
            (folder/"fixed.json").write_text(json.dumps(dict(formal={**baseline,"n":8})))
            with self.assertRaises(AssertionError):
                score.controls(root,arms)
            with self.assertRaises(AssertionError):
                score.controls(root,["../incorrect"])

    def test_three_factor_order_balances_positions(self):
        from width_compare import schedule
        jobs=list(schedule(8))
        self.assertEqual(len(jobs),8*8*2)
        for n in (8192,32768):
            rows=[[mask for i,ctx,mask in jobs if i==r and ctx==n] for r in range(8)]
            for row in rows:
                self.assertEqual(sorted(row),list(range(8)))
                for a,b in zip(row[::2],row[1::2]):
                    self.assertEqual(a^b,7)
            for rank in zip(*rows):
                self.assertEqual(sorted(rank),list(range(8)))

    def test_reused_activation_row_and_constant_loop(self):
        import shutil
        import build_regions_static as loops
        from build_row_cache import reuse,NAME
        backend=ROOT/"src/lowbit_ops/backends/kunlun_p800"
        native=backend/"native"
        raw=(backend/NAME).read_text()
        for alt in (False,True):
            s=reuse(raw,alt)
            self.assertIn("encode_bf16_cached<false>",s)
            self.assertIn("encode_o_vector_inv(",s)
            self.assertEqual(s.count("GM2LM_ASYNC("),2)
            self.assertEqual(s.count("LM2GM_ASYNC("),2)
            self.assertIn("packed[bank]",s)
            self.assertIn("stage<width;stage+=panel",s)
            self.assertIn("words[width / 4]",s)
            self.assertIn("stage==width/2",s)
            old=reuse(raw,alt,half_cache=False)
            self.assertEqual(old.count("GM2LM_ASYNC("),1)
            self.assertIn("start < width; start += panel",old)
        self.assertEqual((backend/"projection_o_cache.xpu").read_text(),
                         s.replace("encode_o_vector_inv(","row_interleaved("))
        with TemporaryDirectory() as private:
            base=Path(private)
            for source in ("cohort_vector.xpu","prefill_vector_guard.xpu"):
                shutil.copyfile(native/source,base/source)
            loops.build(base)
            original=(native/"cohort_vector.xpu").read_text()
            stat=(base/"static64_order.xpu").read_text()
            self.assertEqual(original.replace("regions_per_block = 8;","regions_per_block = 64;")
                              .replace("vector_order_regions(","order64("),stat)
            self.assertIn("int regions_per_block)",(base/"sweep_regions.xpu").read_text())
            self.assertIn("stripe<64;",(base/"static64_check.xpu").read_text())
            self.assertIn("stripe<tasks;",(base/"sweep_guard.xpu").read_text())

    def test_location_formula_visits_each_query_once(self):
        seen=bytearray(262144)
        for src in range(262144):
            sub=src%64
            token=(src//16384)*512+(src%4096)//512*64+sub
            head=((src%16384)//4096)*8+(src%512)//64
            qid=token*32+head
            physical=head*8192+token
            inv=((((physical%8192//512)*4+(physical//65536))*8+token%512//64)*8+head%8)*64+sub
            self.assertEqual(src,inv)
            self.assertFalse(seen[qid])
            seen[qid]=1
        self.assertTrue(all(seen))

    def test_wider_launch_preserves_every_task(self):
        from edge_plan import candidate
        folder=ROOT/"src/lowbit_ops/backends/kunlun_p800"
        self.assertEqual(candidate(folder,8,False),{})
        for tasks in (16,32,64,128):
            for enable in (False,True):
                files=candidate(folder,tasks,enable)
                self.assertEqual(len(files),4+2*enable)
                grid=512//tasks
                self.assertIn(f"order[({grid} if vector else 64,)]",files["prefill/cohort_buckets.py"])
                self.assertIn(f"_kernel()[({grid},)]",files["prefill/vector_guard_raw.py"])
                self.assertIn(f"block*{tasks}+stripe",files["native/prefill_vector_guard.xpu"])
                self.assertIn(f"regions_per_block = {tasks}",files["native/cohort_vector.xpu"])
                self.assertIn("_merge_kernel()[(64,)]",files["prefill/vector_guard_raw.py"])
                for cores in (8,64):
                    coverage=[g*tasks+k for g in range(grid) for c in range(cores)
                              for k in range(c,tasks,cores)]
                    self.assertEqual(sorted(coverage),list(range(512)))

    def test_xpu_edge_io_panels(self):
        from build_edge_io import pipe,FILE,ENTRY
        folder=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"
        for kind,stem in FILE.items():
            raw=(folder/(stem+".xpu")).read_text()
            with self.assertRaises(AssertionError):
                pipe(raw,kind,16)
            for panel in (4,8):
                src=pipe(raw,kind,panel)
                self.assertEqual(src.count("{"),src.count("}"))
                self.assertEqual(src.count("void "+ENTRY[kind]+"("),1)
                self.assertNotIn("[(n)]",src)
                self.assertLess(src.index("GM2LM_ASYNC"),src.index("for(;cursor"))
                self.assertIn("slot=other",src)
                self.assertIn("slot^1",src)
                self.assertIn("<=12608",src)
                if kind=="o":
                    self.assertEqual(src.count("const int destination=token*32+head;"),2)
                    self.assertLess(src.index("row_source[other][row]"),src.index("forward+(cursor+stride)"))
                    self.assertIn("bf16_from_float(a)|(bf16_from_float(b)<<16)",src)
                else:
                    self.assertIn("code_pairs(even,inverse)|(code_pairs(odd,inverse)<<16)",src)
        for ncore in (8,64):
            for p0 in (4,8):
                for tile in (256,512,1024,2048,4096):
                    rows=[]
                    for core in range(ncore):
                        reads={}
                        stores=[]
                        pos=core*p0
                        if pos>=tile:
                            continue
                        reads[0]=pos
                        step=ncore*p0
                        slot=0
                        while pos<tile:
                            self.assertEqual(reads[slot],pos)
                            if pos+step<tile:
                                reads[slot^1]=pos+step
                            if pos>core*p0:
                                stores.append(pos-step)
                            pos+=step
                            slot^=1
                        stores.append(pos-step)
                        rows+=stores
                    self.assertEqual(sorted(rows),list(range(0,tile,p0)))

    def test_source_revisions(self):
        harness=ROOT/"benchmarks/kunlun_p800/harness"
        worker=ROOT/"src/lowbit_ops/integrations/vllm/kunlun_p800"
        for ours in (False,True):
            root=harness if ours else harness/"official"
            text=(root/("model_timeline.py" if ours else "model_timeline_official.py")).read_text()
            driver=stage.main_driver(text,ours)
            compile(driver,"test_driver","exec")
            compile(stage.timeline(((worker if ours else root)/"timeline_worker.py").read_text()),
                    "test_timeline","exec")
            audit=stage.trajectory((root/"p800_portable_progress.py").read_text())
            self.assertIn("len(prompt) // CHUNK",audit)
            self.assertIn('token_hash(response) != OUTPUT_HASH',audit)
            self.assertIn('max_num_batched_tokens=CHUNK',driver)
            self.assertIn('FULL_DECODE_ONLY',driver)
            self.assertIn('install_native_audit", fixed',driver)
            if ours:
                self.assertIn('report["layout_proof"]',driver)
                self.assertIn('return lengths.history(',driver)
            with self.assertRaises(RuntimeError):
                stage.trajectory(audit)

    def test_prefix_order_and_event_lengths(self):
        contexts=list(d.CONTEXTS)
        self.assertEqual(score.inputs()["32768"],
            "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432")
        rows=list(d.schedule(9))
        self.assertEqual(len(rows),36)
        for offset in range(4):
            self.assertEqual(set(n for _,n in rows[offset:16:4]),set(contexts))
        for i,n in enumerate(contexts,1):
            ev=[(f"P{j+1}",8192,1.) for j in range(i)]
            ev+=[(f"D{j+1:03d}",1,2.) for j in range(127)]
            self.assertEqual(d.event_rows({},ev,n)["phase_event_ms"][-1],["D",127,254.])
            with self.assertRaises(AssertionError):
                d.event_rows({},ev[:-1],n)
            with self.assertRaises(AssertionError):
                d.event_rows({},ev,4096)

    def test_complete_source_paragraph_preserved(self):
        ids=[1]*32+[2]+[3]*20333+[2]+[4]*251+[2]
        ids+=[5]*(32768-5-len(ids))+[2,7,8,9,10]
        example=dict(input=ids,tokens=len(ids),request_sha256=panels.ids_hash(ids),
                     starts=[20367],docs=2,domain="squad",id="independent",difficulty=1)
        for n in d.CONTEXTS:
            out,docs,kept=panels.shorten(example,({2},7,8),n)
            self.assertEqual((len(out),docs,kept),(n,1,252))
            self.assertEqual(out[-5:],[2,7,8,9,10])
            self.assertEqual(out.count(4),251)
            if n==32768:
                self.assertEqual(out,ids)
        with self.assertRaises(AssertionError):
            panels.shorten(dict(example,starts=[20366]),({2},7,8),8192)

    def test_recheck_nine_pairs(self):
        if not (LAB.parent/"evidence/prefix_lengths.json").exists():
            self.skipTest("public comparison has not been staged")
        evidence=json.loads((LAB.parent/"evidence/prefix_lengths.json").read_bytes())
        control=json.loads((LAB.parent/"evidence/stage_fixed.json").read_bytes())["evidence"]
        self.assertEqual(score.compare(evidence["raw"],control),evidence["report"])
        arm=evidence["raw"]["early-flags"]
        arm["rows"][0]["graphs"]-=1
        with self.assertRaises(AssertionError):
            score.valid_run(arm,"early-flags",control["early-flags"])

    def test_flow_options_preserve_math(self):
        kernel=ROOT/"src/lowbit_ops/backends/kunlun_p800/native/p800_critical_early_kv.xpu"
        src=kernel.read_text()
        for name in VARIANTS:
            code=specialize(src,name)
            self.assertEqual(code.count("__builtin_xpu_mm("),src.count("__builtin_xpu_mm("))
            self.assertEqual(code.count("__builtin_xpu_mm_acc("),src.count("__builtin_xpu_mm_acc("))
            self.assertEqual(code.count("void p800_critical_early_kv("),1)
            self.assertEqual("staged Q touches" in code, "q" in name)
            self.assertEqual("extra DMA buffer" in code, "o" in name)

    def test_persistent_task_placement(self):
        import causal_placement as b
        for n in (8192,16384):
            peaks=[]
            for order in ("base","bal6","rev6","str8","flat"):
                tasks=b.placement(n,order)
                self.assertEqual(sorted(tasks),list(range(512)))
                chains=[tasks[i::192] for i in range(192)]
                self.assertEqual([len(c) for c in chains],[3]*128+[2]*64)
                cost=lambda task:b.token_cost(task)+(n-8192)//64+6
                peaks.append(max(sum(map(cost,c)) for c in chains))
            self.assertLess(peaks[1],peaks[0])
            self.assertEqual(peaks[1],peaks[2])

    def test_first_count_is_an_exact_occupancy_test(self):
        # No assumption that a request occupies low, distinct page IDs.
        for ids,length in (([259,2],129),([0,0],129),([66,14,157],256),
                           ([120,199,259],257),([-1,87,281],384)):
            counts=[[0]*128 for _ in range(260)]
            live=set()
            for j in range(length):
                slot=ids[j//128]
                if 0<=slot<260:
                    counts[slot][j%128]+=1
                    live.add(slot)
            self.assertEqual(live,{p for p,x in enumerate(counts) if x[0]})
            for group_size in (4,8):
                flags=[sum(x[0] for x in counts[pos:pos+group_size])
                       for pos in range(0,len(counts),group_size)]
                self.assertEqual({i for i,x in enumerate(flags) if x},{p//group_size for p in live})

    def test_equal_tokens_are_insufficient_for_logit_equivalence(self):
        import prefix_logits
        from copy import deepcopy
        w=ROOT/"src/lowbit_ops/integrations/vllm/kunlun_p800/portable_timeline_worker.py"
        compile(prefix_logits.worker_code(w.read_text()),"audit","exec")
        items=[dict(index=j,length=n,prompt=score.inputs()[str(n)],graphs=127,forced=128,
                   pages=n//128+1,page_order_sha256="0"*64,logits=dict(rows=128,full_logits_sha256="a"*64))
                   for j,n in d.schedule(1)]
        obs=dict(done=True,board="same",rows=items)
        other=deepcopy(obs)
        self.assertEqual(prefix_logits.compare(obs,other),512)
        other["rows"][0]["logits"]["full_logits_sha256"]="b"*64
        with self.assertRaisesRegex(AssertionError,"logit mismatch"):
            prefix_logits.compare(obs,other)
        other["rows"][0]["page_order_sha256"]="2"*64
        with self.assertRaisesRegex(AssertionError,"different allocation"):
            prefix_logits.compare(obs,other)

    def test_strides_only_permute_work(self):
        from decode_stride import pids
        import math
        for g,choices in ((4,[1,69,77,97]),(8,[1,37,47,49])):
            expected={(j,h) for j in range(math.ceil(260/g)) for h in range(4)}
            for step in choices:
                u=list(pids(step,g))
                self.assertEqual(len(expected),len(u))
                self.assertEqual(set(u),expected)
        with self.assertRaises(ValueError):
            list(pids(2,8))
        self.assertEqual({i*183%1040 for i in range(1040)},set(range(1040)))

    def test_all_physical_group_masks_preserve_slot_order(self):
        from decode_stride import pack_visits
        for mask in range(256):
            v=[2*int((mask>>(i%8))&1) for i in range(260)]
            words=pack_visits(v)
            self.assertEqual(len(words),99)
            self.assertEqual(words[65],0)
            for size,codes in [(4,words[:65]),(8,words[66:])]:
                live=[part*size+((word>>(4+3*i))&(size-1))
                      for part,word in enumerate(codes) for i in range(word&15)]
                self.assertEqual(live,[i for i,q in enumerate(v) if q])
                self.assertLess(max(codes),1<<28)

    def test_paired_ci_keeps_all_lengths_together(self):
        try:
            from panel_precision import draws,DOMAINS,CONTEXTS
        except ModuleNotFoundError as exc:
            if exc.name=="numpy":
                self.skipTest("Requires numpy for public QA analysis")
            raise
        groups={key:[[key+"a"],[key+"b",key+"c"]] for key in DOMAINS}
        meta=[(j,d,d+suffix,n) for d in DOMAINS for j,suffix in enumerate("abc") for n in CONTEXTS]
        x=[[int((r[0]+r[3]//8192)%2==1),0,0,0,1,2,4] for r in meta]
        y=[[1-r[0],0,0,0,2,4,8] for r in x]
        t=draws(meta,x,y,groups,128)
        self.assertEqual(t["across_delta95"],[0.,0.])
        self.assertEqual(t["across_speed95"],[[2.,2.]]*3)

    def test_tle_skip_checks_count_before_score(self):
        from build_sparse_bridge import generate,extend
        path=ROOT/"src/lowbit_ops/backends/kunlun_p800/decode_pair_fp16_bridge_variants.xpu"
        full=extend(path.read_text())
        self.assertTrue(full.startswith(path.read_text()))
        self.assertEqual(full.count("void bridge_live_"),2)
        self.assertEqual(full.count("void grouped_bridge("),1)
        for mode in ("first","mapped","sparse"):
            code=generate(path.read_text(),mode)
            self.assertIn("void bridge_live_"+mode+"(",code)
            self.assertIn("stats[2*j]=-65504.f",code)
            self.assertEqual("t*183" in code,mode=="mapped")
            if mode!="sparse":
                self.assertLess(code.index("visits[0] > 0.f"),code.index("GM2LM_ASYNC(scores +"))

    def test_one_invalid_layout_disqualifies_a_schedule(self):
        import decode_screen as screen
        timing=dict(us=21,samples=[21]*9)
        doc=dict(cases={k:dict(pages=1,live4=1,live8=1,flag_errors=0,
                  timing=dict(base=timing,gen=timing,joined_4=timing,joined_8=timing),
                  loop_diffs={"4":[0]*5,"8":[0]*5}) for k in screen.MAPS})
        self.assertEqual(len(screen.summary(doc)),2)
        doc["cases"]["random_8319"]["loop_diffs"]["4"][0]=1
        self.assertEqual(set(screen.summary(doc)),{"joined_8"})
        doc["cases"]["tail_128"]["flag_errors"]=1
        with self.assertRaisesRegex(AssertionError,"activation flags"):
            screen.summary(doc)

    def test_floor_probes_keep_all_joins(self):
        import prefix_floor
        stem="p800_critical_early_kv"
        k=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"/(stem+".xpu")
        src=specialize(k.read_text(),"qom")
        for mode in prefix_floor.MODES:
            alt=prefix_floor.edits(src,mode)
            self.assertIn("void px_drop_"+mode+"(",alt)
            self.assertNotIn("void "+stem+"(",alt)
            for event in ("bank_wait<","bank_signal<","__builtin_xpu_xwait(","__builtin_xpu_xsignal("):
                self.assertEqual(src.count(event),alt.count(event))

    def test_tile_arguments_follow_one_header(self):
        src=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"
        with TemporaryDirectory() as t:
            temp=Path(t)
            for path in [src/"p800_critical_early_kv.xpu",*src.glob("*compact_causal_key384.hpp")]:
                (temp/path.name).write_bytes(path.read_bytes())
            for w in WIDTHS[1:]:
                prepare(temp,w)
                text=(temp/f"px_k{w}.xpu").read_text()
                self.assertIn(f"constexpr int keys = {w};",text)
                self.assertNotIn("causal_key384.hpp",text)
                self.assertIn("void px_k"+str(w)+"(",text)
                self.assertIn("static_assert",text)
                self.assertIn("qk_compact",text)


if __name__=="__main__":
    unittest.main()
