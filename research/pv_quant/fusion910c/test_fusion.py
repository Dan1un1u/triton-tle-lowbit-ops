"""Local structural tests. No inference, NPU, model or task assets required."""
from pathlib import Path
import sys
from collections import Counter
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

from campaign import parts, SETS  # noqa: E402
import score  # noqa: E402
import layer_plan  # noqa: E402
import timing  # noqa: E402
import device_report  # noqa: E402


def plan():
    return dict(float_mid=False, float_layers=[0,1,*range(42,48)],sha="p",mid_sha="m",
                inner_sha="f",inner_mid_sha="t",
                fusion_policy=dict(extra_fp=[],keep_orbit=[],series={},
                                   buffers={"control":"stock","control16":"stock",
                                            "pv":"stock","pv16":"stock"}))


def trial(key,cfg):
    hits=[(layer,c,layer_plan.proof(cfg,key,layer,c)) for layer in range(48) for c in layer_plan.LENGTHS]
    return dict(output_token_sha256="yes",decode_graph_replays=127,
                pv_workers=[dict(rank=i,mode=key,hits=list(hits)) for i in range(2)],
                attention_dispatch=[dict(rank=i,expanded_layers=0,context_calls={str(c):48 for c in layer_plan.LENGTHS})
                                   for i in range(2)])


class Dispatch(unittest.TestCase):
    def test_striped_affine_coverage(self):
        import wide_issue
        for n in (2, 4, 6, 8, 16, 32, 64):
            seen = []
            for base, scale, count in wide_issue.tile(n):
                for r in range(count):
                    stripe, row = divmod(base // 128 + r, 64)
                    self.assertEqual(scale + 16*r, 16*row)
                    seen.append((stripe, row))
            self.assertEqual(sorted(seen), [(s,r) for s in range(4) for r in range(64)])

    def test_time_units(self):
        import release
        a = [[(2,1,3.1)] * 2, [(2,1,3.1)] * 2]
        b = [[(3,2,5.1)] * 3]
        got = release.summary(a, b, n=100)
        self.assertEqual(got["n"], 4)
        self.assertEqual(got["wall_ratio_ci"], [5.1/3.1]*2)
        self.assertGreater(got["headroom_ms"], 0)

    def test_flattened_reference(self):
        import numeric_audit
        d = [dict(test=dict(l2=0.01,error_sq=0.01,reference_sq=100)),
             dict(test=dict(l2=0,error_sq=0,reference_sq=300))]
        z = numeric_audit.errors(d, "test")
        self.assertEqual(z["pooled"],.005)
        self.assertEqual(z["above_or_equal_1pct"], 1)

    def test_seeds(self):
        import seeded
        import tasks
        self.assertEqual(set(map(int, tasks.EXTRA)),set(seeded.SEEDS))
        values=[81934062,2026122100,*seeded.SEEDS]
        self.assertTrue(all(abs(a-b) >= 216 for i,a in enumerate(values) for b in values[i+1:]))

    def test_scale_swap(self):
        import scale_pair
        self.assertIn("self._v_tables",scale_pair.worker(True))
        self.assertNotIn("self._v_tables",scale_pair.worker(False))
        original=[["ka","va"],["kb","vb"]]
        altered=[["ka","v1"],["kb","v2"]]
        def case(order):
            row=dict(calls=[144,144],floating_calls=[24,24],graph_replays=127)
            return dict(order=order,guard=dict(row,installed=altered),a_table=dict(row,installed=original))
        trial=dict(pv=dict(projected=dict(source=scale_pair.tables.VALUE,selected=scale_pair.PROJECTED,
                                          paired=True)),
                   kv_install=[dict(tables=pair) for pair in altered],
                   retrieval=[case(["guard","a_table"]),case(["a_table","guard"])])
        trial["kv_after"]=trial["kv_install"]
        self.assertEqual(scale_pair.proof(trial)["control"],original)
        trial["retrieval"][0]["a_table"]["installed"]=altered
        with self.assertRaises(AssertionError):
            scale_pair.proof(trial)
        trial["retrieval"][0]["a_table"]["installed"]=[["wrong","va"],["kb","vb"]]
        with self.assertRaises(AssertionError):
            scale_pair.proof(trial)

    def test_writer_trial(self):
        import writer_trial
        const=writer_trial.estimate([.5]*24,n=200)
        self.assertEqual(const,dict(paired_ms=.5, positive=24, interval=[.5,.5]))
        self.assertEqual(writer_trial.estimate([-1,1]*12,n=200)["paired_ms"],0.0)
        self.assertEqual(writer_trial.estimate([-1,1]*12,n=200)["positive"],12)

    def test_profile_writer(self):
        steps=[(i,2,"fusion_token_32","0") for i in range(48)]
        self.assertEqual(device_report.writer_profile(steps,False,True)["total_us"],96)
        with self.assertRaises(AssertionError):
            device_report.writer_profile(steps,False,None)
        with self.assertRaises(AssertionError):
            device_report.writer_profile(steps[:-1],False,True)

    def test_clustered_intervals(self):
        import quality_matrix as qa
        # Repetition within a source does not create new independent articles.
        clusters = {"a":0, "b":0, "c":1}
        delta = {"a":1, "b":1, "c":-1}
        self.assertEqual(qa.cluster_units(delta,clusters),[(2,2),(-1,1)])
        rows = {"squad":{m:{k:{"correct":int(z==sign),"token_f1":int(z==sign)}
                                 for k,z in delta.items()}
                         for m,sign in [("native",-1),("test",1)]}}
        stats=qa.by_source(rows,[("test","native")],clusters,500)
        self.assertEqual(stats["documents"],2)
        self.assertEqual(stats["squad"]["test_minus_native"]["correct"]["interval"],[-100,100])
        self.assertAlmostEqual(stats["stratified"]["test_minus_native"]["macro_pp"],100/3)

    def test_pair_same_document(self):
        import replication
        old = {"native":{"a":{"correct":0}, "b":{"correct":1}},
               "wide":{"a":{"correct":1}, "b":{"correct":1}}}
        new = {"native":{"a":{"correct":0}, "b":{"correct":0}},
               "fused":{"a":{"correct":0}, "b":{"correct":0}}}
        report = replication.repeated({"task":old}, {"task":new}, "fused", set())
        self.assertEqual(report["requests"], 2)
        self.assertEqual(report["tasks"]["task"]["correct"]["native"], .25)
        self.assertEqual(report["tasks"]["task"]["correct"]["fusion"], .5)
        self.assertEqual(report["differences"]["macro_pp"], 25)
        self.assertEqual(report["tasks"]["task"]["fusion_correctness_changes"],2)

    def test_do_not_pool_different_pv(self):
        import replication
        a = dict(fp16=True, calibration="static", value=None, token=None, variants={"q":1})
        self.assertEqual(replication.same_policy(a,dict(a,value="a")), ["value"])
        with self.assertRaises(AssertionError):
            replication.same_policy(a,dict(a,variants={"q":2}))

    def test_route(self):
        cfg=plan()
        self.assertEqual(timing.proof(trial("guard",cfg),cfg,"guard","yes"),
                        {"pv":80,"pv16":40,"control":16,"control16":8})
        self.assertEqual(timing.proof(trial("inner16",cfg),cfg,"inner16","yes"),
                         {"control":96,"control16":48})
        cfg["float_mid"]=True
        self.assertEqual(timing.proof(trial("guard",cfg),cfg,"guard","yes"),
                         {"pv":80,"control":16,"control16":48})

    def test_fp16_scores_do_not_change_controls(self):
        cfg=plan()
        p=cfg["fusion_policy"]
        p["fp16_scores"]=True
        p["keep_orbit"]=[15,32,34,36]
        p["buffers"].update(mix16="prefix")
        p["series"]={str(c):dict(binary="mix16",sha="wide") for c in layer_plan.LENGTHS}
        self.assertEqual(timing.proof(trial("guard",cfg),cfg,"guard","yes"),
                         {"mix16":108,"pv16":12,"control16":24})
        self.assertEqual(timing.proof(trial("orbit8",cfg),cfg,"orbit8","yes"),
                         {"pv":80,"pv16":40,"control":16,"control16":8})
        self.assertEqual(layer_plan.select(cfg,"frozen",47,32768),"s8")
        self.assertEqual(layer_plan.select(cfg,"shadow",47,32768),"control16")
        self.assertEqual(layer_plan.select(cfg,"guard",34,24576),"pv16")

    def test_value_writer_requires_evidence(self):
        cfg=plan()
        cfg["value_writer"]={"variant":"128_0"}
        x=trial("guard",cfg)
        for worker in x["pv_workers"]:
            worker.update(v_calls=48,v_layers=48,v_checked=48)
        timing.proof(x,cfg,"guard","yes")
        x["pv_workers"][1]["v_calls"]=47
        with self.assertRaises(AssertionError):
            timing.proof(x,cfg,"guard","yes")

    def test_prefix_executed_once(self):
        cfg=plan()
        p=cfg["fusion_policy"]
        p["buffers"].update(mix16="prefix",mix="prefix")
        p["series"]={str(c):dict(binary=("mix16" if c==16384 else "mix"),sha=str(c))
                     for c in layer_plan.LENGTHS}
        p["keep_orbit"]=[15,32,34,36]
        calls=timing.proof(trial("guard",cfg),cfg,"guard","yes")
        self.assertEqual(calls,dict(control16=8,control=16,mix16=36,mix=72,pv16=4,pv=8))
        for label in ("guard","shadow","orbit8","inner16"):
            for i in range(48):
                seq=[]
                for c in layer_plan.LENGTHS:
                    choice=layer_plan.select(cfg,label,i,c)
                    seq.append(layer_plan.preparation(cfg,choice,i,c,label))
                self.assertEqual([r[1] for r in seq],[True,False,False])
                self.assertEqual(len({r[0] for r in seq}),1)
        self.assertEqual(layer_plan.proof(cfg,"shadow",30,24576),"24576")
        self.assertEqual(layer_plan.proof(cfg,"orbit8",30,24576),"p")

    def test_unsafe_promotion(self):
        import dispatch
        for variant in ("no-mass","r7","r7+den","qfour+fastsum","qfour+cp",
                        "prefix","native","center","den","wide","qfour+qfour",
                        "r7+den+center+native+prefix+presum"):
            with self.assertRaises(ValueError):
                dispatch.safe_recipe(variant)
        dispatch.safe_recipe("qfour+r7+den+center+native+prefix")

    def test_unchanged_control(self):
        cfg=plan()
        p=cfg["fusion_policy"]
        p["buffers"]["mix"]="vfast"
        p["series"]={str(c):dict(binary="mix",sha="x") for c in layer_plan.LENGTHS[1:]}
        p["extra_fp"]=[4]
        p["keep_orbit"]=[5]
        self.assertEqual(layer_plan.proof(cfg,"guard",3,24576),"x")
        self.assertEqual(layer_plan.proof(cfg,"guard",4,24576),"f")
        self.assertEqual(layer_plan.proof(cfg,"shadow",5,24576),"p")
        self.assertEqual(layer_plan.proof(cfg,"orbit8",4,24576),"p")
        self.assertEqual(layer_plan.proof(cfg,"guard",47,32768),"f")
        self.assertEqual(layer_plan.preparation(cfg,"mix",3,24576,"guard"),("vfast",True))
        self.assertEqual(layer_plan.preparation(cfg,"mix",3,32768,"guard"),("vfast",False))

    def test_rank_swap_or_stale_object_is_detected(self):
        cfg=plan()
        for change in ("hash","rank","token","count","replays"):
            z=trial("guard",cfg)
            if change=="hash":
                z["pv_workers"][1]["hits"][-1]=(47,32768,"p")
            elif change=="rank":
                z["pv_workers"][1]["rank"]=0
            elif change=="token":
                z["output_token_sha256"]="no"
            elif change=="count":
                z["attention_dispatch"][0]["context_calls"]["16384"]=47
            else:
                z["decode_graph_replays"]=126
            with self.assertRaises(AssertionError):
                timing.proof(z,cfg,"guard","yes")


class Assessment(unittest.TestCase):
    def test_heldout(self):
        totals=Counter()
        slots=set()
        for name,_,rows in parts():
            k=0
            for part in rows:
                op,num,start,count=part.split(":")
                self.assertEqual(int(start),0)
                self.assertNotIn((op,num),slots)
                slots.add((op,num))
                k+=int(count)
            self.assertLessEqual(k,216)
            totals[name]+=k
        self.assertEqual(totals,{n:sum(s[2]) for n,s in SETS.items()})
        self.assertEqual(sum(totals.values()),1627)
        self.assertEqual(len(list(parts())),9)

    def test_field_positions(self):
        row=dict(field_mask=[1]*6+[0,0],numbers=8,correct=False,recovered=8)
        self.assertEqual(score.score(row,"records"),{"correct":0,"fields":.75})
        row["correct"]=True
        with self.assertRaises(AssertionError):
            score.score(row,"records")

    def test_paired(self):
        self.assertEqual(score.paired([0,1],[1,0])["pp"],0)
        self.assertEqual(score.paired([0,0],[1,1])["interval"],[100.,100.])
        self.assertEqual(timing.compare([[2,1,3]],[[1,1,2]])["paired_saved_ms"],[1,0,1])
        with self.assertRaises(AssertionError):
            score.paired([1]*3,[1]*2)
        with self.assertRaises(AssertionError):
            timing.compare([],[])

    def test_profiles_are_disjoint(self):
        rows=[]
        for i in range(48):
            rows.append((10*i,6.,"FusedInferAttentionScore","46"))
            rows.append((10*i,8.,"flagos_swiglu_band_32_0","36"))
        for i in range(97):
            rows.append((i*2,1.,"AivKernel","46"))
            rows.append((i*2,1.,"hcom_allReduce","N/A"))
            rows.append((i*3,2.,"allreduceAicpuKernel","11"))
        rows.append((490,2.,"hcom_allGather","N/A"))
        result=device_report.breakdown(sorted(rows),False)
        self.assertEqual(sum(result["disjoint_us"].values()),492.)
        self.assertEqual(result["by_op_us"]["SwiGLU"],384.)
        # Of 96 visible us, 19 are covered by TP on the critical stream.
        self.assertEqual(result["disjoint_us"]["SwiGLU"],96.-19.)


class Aggregate(unittest.TestCase):
    def test_requests_not_fields_are_resampling_units(self):
        import quality_matrix
        groups={"a":{"native":{"x":{"correct":0,"fields":.5}},
                     "guard":{"x":{"correct":1,"fields":1.}}},
                "b":{"native":{"j":{"correct":1},"k":{"correct":1}},
                     "guard":{"k":{"correct":0},"j":{"correct":1}}}}
        out=quality_matrix.analyze(groups,[("guard","native")])
        self.assertEqual(out["exact"]["guard"]["n"],3)
        self.assertEqual(out["tasks"]["a"]["fields"]["count"]["native"],4)
        self.assertEqual(out["tasks"]["a"]["fields"]["comparisons"]["guard_minus_native"]["n"],1)
        self.assertEqual(out["paired"]["guard_minus_native"]["pooled_pp"],0)
        self.assertEqual(out["paired"]["guard_minus_native"]["macro_pp"],25)
        groups["b"]["guard"]["i"]=groups["b"]["guard"].pop("k")
        with self.assertRaises(AssertionError):
            quality_matrix.tables(groups["b"],[("guard","native")])


class PagedValues(unittest.TestCase):
    def test_center_ties_and_signs(self):
        # Exhaust the constructive half-way case and the adjacent totals on
        # both sides. The sum of 8192 signed codes is always within this range.
        for raw in range(-1048576,1048577):
            num=15*raw
            got=(num+65535+((num>>17)&1))>>17
            if got!=round(num/131072):
                self.fail((raw,got))

    def test_full_value_coverage_and_slot(self):
        for rows in (64,128,256):
            groups=set()
            for core in range(48):
                group=core%8
                for j in range(core//8,32768//rows,6):
                    page,local=divmod(j,512//rows)
                    dst=(page*8+group)*512*32+local*(rows*32)
                    self.assertNotIn(dst,groups)
                    groups.add(dst)
            self.assertEqual(groups,set(range(0,32768*256,rows*32)))
        for slot in range(128):
            for tile in range(8):
                start=tile*32
                base=64*512*256+start*512+(slot&127)*32
                self.assertEqual(base,((64*8+tile)*512+slot)*32)
                self.assertLess(base+31,65*512*256)

    def test_pack_layout(self):
        # Match the 48-core CCE traversal to the independent mathematical
        # arrangement [page, head, 128-key block, 16-channel strip, row, col].
        inputs=set()
        outputs=set()
        for core in range(48):
            g=core%8
            for n in range(core//8,256,6):
                page,part=divmod(n,4)
                inputs.add(((page*8+g)*4+part))
                dst=(((page*2+g//4)*4+part)*4+g%4)*4096
                outputs.add(dst//4096)
                for row in (0,3,17,127):
                    for col in (0,15,16,31):
                        t=dst+col//16*2048+row*16+col%16
                        ch=(g%4)*32+col
                        ref=((((page*2+g//4)*4+part)*8+ch//16)*128+row)*16+ch%16
                        self.assertEqual(t,ref)
        self.assertEqual(inputs,set(range(2048)))
        self.assertEqual(outputs,inputs)


class Workload(unittest.TestCase):
    @staticmethod
    def rows():
        import workload as w
        return {ds:{f"{ds}-{i:02}":0 for i in range(22,-1,-1)} for ds in w.SETS}

    def test_no_mismatched_table_repeats(self):
        import table_repeat as check
        import tables
        import scale_pair
        original=dict(scales=[tables.KEY,tables.VALUE],fp16=True,token="t",value="v",plan=[0,1])
        projected=dict(original,scales=[tables.KEY,scale_pair.PROJECTED])
        check.verify_policy(projected,original)
        for wrong in (dict(projected,plan=[0,2]),dict(projected,token="u"),original):
            with self.assertRaises(AssertionError):
                check.verify_policy(wrong,original)
        rows={"fused":{"a":1},"native":{"a":1}}
        out={"fused":{},"native":{}}
        with self.assertRaises(AssertionError):
            check.combine(out,rows,"fused",{"a"})
        check.combine(out,rows,"fused",set())
        with self.assertRaises(AssertionError):
            check.combine(out,rows,"fused",set())

    def test_forward_reverse_are_hash_balanced(self):
        import workload as w
        rows=self.rows()
        chosen=w.ordered(rows,"forward")
        self.assertEqual(chosen,w.ordered(rows,"reverse")[::-1])
        self.assertEqual(len(chosen),64)
        for ds in rows:
            self.assertEqual([k for d,k in chosen if d==ds],sorted(rows[ds])[:16])
        rows["squad"]["long-22"]=True
        with self.assertRaises(AssertionError):
            w.ordered(rows,"forward")

    def test_generation_disagreement_is_not_a_speed_gate(self):
        import host_stability as diag
        self.assertEqual(diag.counts(["x","y"],["y","y"])["cross_disagreement"],.5)
        self.assertEqual(diag.counts(["x","y"],["y","y"])["stable_but_disjoint"],0)
        self.assertEqual(diag.counts(["x","x"],["y","y"])["stable_but_disjoint"],1)
        self.assertEqual(diag.counts(["x","x"],["x","x"])["all_equal"],1)
        with self.assertRaises(AssertionError):
            diag.counts(["x"],["x","x"])

    def test_host_pair_keeps_the_same_graph(self):
        import host_pair
        self.assertIn("call(",host_pair.LOOP)
        self.assertIn("free=True",host_pair.LOOP)
        self.assertNotIn("begin_fixed_decode",host_pair.LOOP)
        exec_source="def generated():\n"+host_pair.LOOP
        compile(exec_source,"host_pair_test","exec")
        order=[]
        for reverse in (False,True):
            first=[(i//4+i%4+int(reverse))%2 for i in range(64)]
            self.assertTrue(all(sum(first[j::4])==8 for j in range(4)))
            order.append(first[::-1] if reverse else first)
        self.assertTrue(all(a!=b for a,b in zip(*order)))

    def test_pair_whole_requests(self):
        import workload as w
        import workload_audit as a
        other={k:([11.,6.,18.],[5.,5.,12.]) for k in w.ordered(self.rows(),"forward")}
        data=a.compare(other,resamples=100)
        self.assertEqual(data["wall_ci"],[1.5,1.5])
        self.assertEqual(data["requests_at_least_1_5"],64)
        self.assertEqual(data["ratio"],[2.2,1.2,1.5])
        del other[next(iter(other))]
        with self.assertRaises(AssertionError):
            a.compare(other,resamples=100)

    def test_reject_incomplete_or_forced_bf16_requests(self):
        import workload as w
        import workload_audit as a
        rows=self.rows()
        keys=w.ordered(rows,"forward")
        spec=dict(direction="forward",common=w.COMMON,sha=w.PROMPTS["forward"],
                  per_task=16,order=list(map(list,keys)))
        items=[dict(task=task,input_sha=digest,replays=[127,127],
                    metrics=dict(prefill_s=1.,decode_s=.5,wall_s=1.6,
                                 output_token_sha256="b"*64)) for task,digest in keys]
        cfg=dict(tensor_parallel_size=2,max_num_seqs=1,enforce_eager=False,enable_prefix_caching=False)
        setup=dict(graph="FULL_DECODE_ONLY",input_tokens=32768,prefill_chunk=32768,output_tokens=128,
                   decode_prefix=False,config=cfg)
        report=dict(completed=True,physical_devices=[4,5],workload=spec,setup=setup,multi=items)
        self.assertEqual(a.check_run(report,2,rows,"bf16")[0],"forward")
        for field,invalid in (("replays",[127,126]),("input_sha",items[1]["input_sha"])):
            saved=items[0][field]
            items[0][field]=invalid
            with self.assertRaises(AssertionError):
                a.check_run(report,2,rows,"bf16")
            items[0][field]=saved
        items[1]["metrics"]["fixed_decode_workers"]=[1]
        with self.assertRaises(AssertionError):
            a.check_run(report,2,rows,"bf16")


class ReductionControls(unittest.TestCase):
    def test_reduction_must_match_both_workers_and_all_48_layers(self):
        from route_patch import PINS
        cfg=plan()
        cfg["reduction"]=dict(kind="scaled",binaries=dict(PINS),audit=False)
        row=trial("guard",cfg)
        for info in row["pv_workers"]:
            info["reduction"]=dict(kind="scaled",binary=PINS["scaled"],layers=list(range(48)),checks=[])
        timing.proof(row,cfg,"guard","yes")
        leaf=row["pv_workers"][1]["reduction"]
        for name,bad in (("binary",PINS["pair"]),("layers",list(range(47))),("checks",[1]),("kind","pair")):
            old=leaf[name]
            leaf[name]=bad
            with self.assertRaises(AssertionError):
                timing.proof(row,cfg,"guard","yes")
            leaf[name]=old
        ctrl=trial("orbit8",cfg)
        for info in ctrl["pv_workers"]:
            info["reduction"]=dict(kind=None,binary=None,layers=[],checks=[])
        timing.proof(ctrl,cfg,"orbit8","yes")
        ctrl["pv_workers"][0]["reduction"]=leaf
        with self.assertRaises(AssertionError):
            timing.proof(ctrl,cfg,"orbit8","yes")

    def test_greedy_order_agreement_uses_matched_requests(self):
        from workload_audit import agreement
        f={("long","x"):"x",("records","r"):"y"}
        r={("records","r"):"w",("long","x"):"x"}
        stats=agreement(dict(forward=f,reverse=r))
        self.assertEqual(stats,dict(total=2,different=1,different_by_task=dict(long=0,records=1)))
        del r["long","x"]
        with self.assertRaises(AssertionError):
            agreement(dict(forward=f,reverse=r))

    def test_parts_selection_rejects_incorrect_outputs(self):
        from route_patch import select
        chips={"times":{k:dict(median_us=v) for k,v in (
            ("arrange-nd32",54),("arrange-index",21),("apply-index",99),
            ("apply-bank8",90),("restore-4",420),("restore-tle",1201))}}
        chips["checks"]=dict.fromkeys(chips["times"],0)
        chips["checks"].update({"powers":0,"arrange-index":4,"apply-bank8":2})
        self.assertEqual(select(chips),dict(arrange="nd32",apply="index",restore="4"))
        chips["checks"]["arrange-nd32"]=1
        with self.assertRaises(ValueError):
            select(chips)

    def test_shifted_bound(self):
        from route_math import BASE_LIMIT, PAD, base_exponent, MAX_SHIFT
        for weight in (0.000005,.0004,.004,.008,.03,1.,100.):
            q=base_exponent(weight)
            for e in range(-38,10):
                gain=min(MAX_SHIFT,q-e)
                worst=BASE_LIMIT*PAD*weight*(2**(e+1))*2**gain
                self.assertLess(8*(worst+0.5),2**31)
        with self.assertRaises(AssertionError):
            base_exponent(float("nan"))

    def test_routed_store_limits(self):
        import itertools
        from struct import pack,unpack
        def f32(q):
            return unpack("<f",pack("<f",q))[0]
        # Exact extrema under all possible prefix sums of up to eight routes.
        bound=2**28-16
        self.assertEqual(bound,f32(bound))
        for values in itertools.product((-bound,bound),repeat=8):
            self.assertTrue(-2**31<=sum(values)<2**31)
        # A test where naive FP32 addition is order-dependent.
        values=[f32(v) for v in (1,1.e-8,-1,0.00001)]
        def accum(xs):
            t=0
            for x in xs:
                t=f32(t+x)
            return t
        perms=list(itertools.permutations(values))
        self.assertGreater(len({accum(xs) for xs in perms}),1)
        self.assertEqual(len({sum(round(x*2**20) for x in xs) for xs in perms}),1)


if __name__=="__main__":
    unittest.main()
