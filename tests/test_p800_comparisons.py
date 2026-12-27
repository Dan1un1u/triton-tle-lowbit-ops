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
    import guard_toggle_score as guard_switch
    import guard_intervals as events
    import phase_attribution as phases
    import member_rebuild as rebuilt
    import serial_sweep as sweep
    import refit_compare
    import omission_score as omit
    import softmax_score as soft
    import scale_cycles as cycles
    import cycle_score as cycle_readback
    import prefix_balance as prefix
    import recovery_fit as recovery
    import numpy as np
    import window_model
    from layout_report import compute as layout_audit
    import group_sensitivity as risks
    from dev_pair import check as compare_clipping


class PhaseAttribution(unittest.TestCase):
    def test_pipeline_rejects_an_impossible_overlap(self):
        tick = dict(wall_us=5., ew=4., mac=4., ds=4., dmai=0., dmao=0., rs=0.,
                    mac_ew_overlap=3., mac_ds_overlap=3., mac_dmai_overlap=0.,
                    dmao_overlap_mac=0., last_retire_lag_us=0., dmao_uncovered=0.)
        unit = dict(samples=[dict(tick, index=i) for i in range(12)], rounds=12, medians=tick)
        wave = dict(launches=12, traced_units={"0": unit})
        self.assertEqual(rebuilt.waves(wave)["mac_ew_overlap"], 3.)
        # Both affected rounds have the same median as before.
        for impossible in (1., 5.):
            unit["samples"][10]["mac_ew_overlap"] = impossible
            with self.assertRaises(AssertionError):
                rebuilt.waves(wave)

    def test_decode_attention_includes_pack_and_bridge(self):
        layer = ["_rmsnorm_decode_split", "_rectangular_gemm", "_decode_qk_norm_rope",
                 "pack_decode_native", *phases.D_ATTN, "_rectangular_gemm",
                 "_rmsnorm_decode_split", "router", "_rectangular_gemm",
                 "_swiglu_int8", "_rectangular_gemm", "combine_decode_routes"]
        seq = layer * 48 + ["_rmsnorm", "_ZN10xblas_xpu317fc_bf16"]
        labels = phases.locate(seq, True)
        self.assertEqual(labels.count("other"), 0)
        for role in phases.DEC:
            self.assertEqual(labels.count(role), 48)
        seq[seq.index("bridge")] = "unknown"
        with self.assertRaises(AssertionError):
            phases.locate(seq, True)


class CycleCertificate(unittest.TestCase):
    def test_rectangles_alone_can_miss_a_constraint(self):
        # Three rows, three panels, intrarow peak ratios of 512. No 2x2
        # rectangle in the positive support has all four entries.
        peak=np.array([[512.,0.,1.],[1.,512.,0.],[0.,1.,512.]])
        answer=cycles.fit(peak,peak>0)
        self.assertEqual(answer["rectangle"],0.)
        self.assertEqual(answer["length"],3)
        self.assertEqual(answer["upper"],9.)
        proof=cycles.certificate(peak,peak>0,answer)
        cert=dict(category="long",mean=9.,rectangle=0.,edges=proof)
        cycle_readback.check_proof(cert)
        with self.assertRaises(AssertionError):
            cycle_readback.check_proof(dict(cert,edges=proof[:-1]))
        required=peak>0
        required[0,2]=False
        self.assertLess(cycles.fit(peak,required)["upper"],cycles.CAP)

    def test_compare_to_every_simple_cycle_on_small_graphs(self):
        from itertools import permutations
        rng=np.random.default_rng(736)
        for count in range(1,6):
            for _ in range(26):
                peak=2.**rng.uniform(-20.,15.,(count,12))
                peak[rng.random(peak.shape)<rng.uniform()]=0.
                required=(peak>0)&(rng.random(peak.shape)>rng.uniform())
                ans=cycles.fit(peak,required)
                graph=ans["edge"]
                direct=max(sum(graph[i,j] for i,j in zip(c,c[1:]+c[:1]))/k
                           for k in range(1,count+1) for c in permutations(range(count),k))
                self.assertAlmostEqual(direct,ans["lower"])
                scaled=peak*np.exp2(ans["exponents"])
                self.assertLessEqual(scaled.max(),1.+1.e-10)
                self.assertTrue((scaled[required]>=2.**(-direct)-1.e-10).all())

    def test_boundary_and_nonfinite(self):
        self.assertEqual(cycles.fit(np.zeros((3,6)),np.zeros((3,6),bool))["upper"],0.)
        for v in (-1.,0.,np.nan,np.inf):
            with self.assertRaises(AssertionError):
                cycles.fit(np.array([[v]]),np.ones((1,1),bool))
        p=np.array([[1.,254.],[254.,1.]])
        self.assertAlmostEqual(cycles.fit(p,p>0)["lower"],cycles.CAP)


class SoftmaxControls(unittest.TestCase):
    def test_triangle_certificate_is_not_the_actual_cross_term(self):
        # Third and fourth rows have identical magnitudes but opposite
        # directions. The last row lies exactly on the acceptance boundary.
        a=np.array([.003,.015,.009,.009,.010])
        b=np.array([.002,.003,.004,.004,0.])
        after=np.array([.005,.012,.005,.013,.010])
        norm=np.arange(1.,6.)**2
        m=soft.error_budget(a*a*norm,b*b*norm,after*after*norm,norm)
        self.assertEqual(m,dict(limit=.01,always_below=1,always_above=1,needs_direction=3,
                                above_in_uncertain=2,crosses_up=1,crosses_down=0))
        with self.assertRaises(AssertionError):
            soft.error_budget([.001**2],[.003**2],[.009**2],[1.])

    def test_keep_correlated_changes_and_one_reference(self):
        # Scaling and PV offsets have opposite signs. Energies alone
        # would incorrectly report a 1.25% error instead of 0.25%.
        d=np.array([0.,.010,0.,-.0075,0.,.001])
        row=dict(gram=np.outer(d,d).tolist(),energy=[1.,1.01**2,.0025**2],
                 fp32_sub_energy=.0025**2 * (1+2.e-8),
                 checked=32*8192*128,repaired=1,invalid_wide=0,algorithm_l2=.0075/1.01,
                 source="test",l2=0.)
        score=soft.aggregate([row])
        self.assertAlmostEqual(score["partial"]["pv"]["pooled"],.0025)
        self.assertAlmostEqual(score["pieces"]["pv"]["pooled"],.0075)
        self.assertAlmostEqual(score["pv_same_contract"]["pooled"],.0075/1.01)
        self.assertEqual(score["improved_with_pv"],1)
        self.assertAlmostEqual(score["interaction"]["cosine_median"],-1.)
        self.assertEqual(score["interaction"]["same_direction_component"],0)
        self.assertEqual(score["fp32_sub_check"]["failures"],1)
        self.assertEqual(score["fp64_check"]["failures"],0)
        with self.assertRaises(AssertionError):
            soft.aggregate([dict(row,energy=[1.,1.01**2,row["fp32_sub_energy"]])])
        self.assertIsNone(soft.aggregate([dict(row,invalid_wide=1)])["wide"])
        with self.assertRaises(AssertionError):
            soft.aggregate([dict(row,gram=np.diag(d*d).tolist())])


class GuardIntervals(unittest.TestCase):
    def test_intersect_same_normalization_only(self):
        timeline=[dict(block=i//48+1,layer=i%48,normal=[0.,250.],
                       COMPACT_COMPUTE_SUBMIT=[-9000.,-8050.],
                       RANGE_FLAGS_READ=[-8000.,8.],REPAIR_PLAN=[32.,87.])
                  for i in range(192)]
        x=events.statistics(timeline)
        self.assertAlmostEqual(x["all"]["RANGE_FLAGS_READ"]["overlap_ms"],192*8.e-3)
        self.assertEqual(x["P3"]["plan_fully_during_norm"],48)
        self.assertEqual(x["P4"]["norm_remaining_at_plan_end_us"],163.)
        for row in timeline:
            row["RANGE_FLAGS_READ"][1]=290.
            row["REPAIR_PLAN"]=[320.,390.]
        stats=events.statistics(timeline)["all"]
        self.assertEqual(stats["RANGE_FLAGS_READ"]["overlap_ms"],48.)
        self.assertEqual(stats["REPAIR_PLAN"]["overlap_ms"],0.)
        timeline[51]["REPAIR_PLAN"][0]=288.
        with self.assertRaises(AssertionError):
            events.statistics(timeline)


class ScheduleAndRecoveryControls(unittest.TestCase):
    def test_assignment_preserves_every_descriptor(self):
        for n in prefix.PREFIX:
            orders=dict(prefix.descriptors(n))
            self.assertEqual(len(orders),len(set(tuple(v) for v in orders.values())))
            for order in orders.values():
                self.assertEqual(sorted(order),list(range(512)))
            self.assertEqual(prefix.load_model(n,orders["greedy3"]),prefix.load_model(n,orders["permuted"]))
            self.assertLess(prefix.load_model(n,orders["greedy3"]),prefix.load_model(n,orders["descending"]))

    def test_integer_model_makespan_is_attained_despite_lane_lengths(self):
        for n in prefix.PREFIX:
            tables=dict(prefix.bounded_orders(n))
            self.assertEqual(len(set(tuple(t) for t in tables.values())),len(tables))
            self.assertEqual(tables["descending"],dict(prefix.descriptors(n))["descending"])
            for k,order in tables.items():
                self.assertEqual(sorted(order),list(range(512)))
                if k=="descending":
                    continue
                offset=int(k[6:]) if k.startswith("offset") else 3
                costs=sorted(prefix.cost(n,t,offset) for t in range(512))
                bound=max((sum(costs)+191)//192,(sum(costs[:384])+127)//128)
                self.assertEqual(prefix.load_model(n,order,offset),bound)
                self.assertEqual(prefix.ceil_bound(n,offset),bound)

    def test_ratio_changes_allowed_only_where_requested(self):
        values=np.arange(3*4*5*2).reshape(3,4,5,2)
        data=([(1,0),(1,3),(3,4)],np.zeros((3,4)),np.ones((3,4)),values)
        choices,_,_,result=recovery.pick(data,[3,2])
        self.assertEqual(choices,[(1,0),(1,3),(3,4),(1,3),(3,4)])
        self.assertTrue((result[:,:,0]==0).all())
        self.assertTrue(np.array_equal(result[:,:,1:3],values[:,:,3]))
        self.assertTrue(np.array_equal(result[:,:,3:],values[:,:,2]))


class OmissionControls(unittest.TestCase):
    def test_best_blend_allows_signed_weight_but_cannot_rotate(self):
        # (1,2) + x*((1,3)-(1,2)) has minimum (1,0) at x=-2.
        g=np.array([[[5.,7.],[7.,10.]],[[1.,1.],[1.,1.]]])
        q=omit.best_blend(g,np.ones(2),0,1)
        self.assertEqual(q,dict(pooled=1.,maximum=1.,failures=2,common=-2.))

    def test_pool_by_output_energy_and_count_violations_per_layer(self):
        n=len(omit.METHODS)
        g=[[0.]*n for _ in range(n)]
        g[0][0]=.000025
        g[1][1]=.0004
        x=dict(reference=1.,gram=g,checked=33554432,hits=1,invalid=0,pairs=640,
               lost=.02,l2=.0001,algorithm_l2=.005)
        y=dict(x,reference=3.,pairs=0,hits=0,lost=0.,gram=[[0.]*n for _ in range(n)],algorithm_l2=0.)
        result=omit.aggregate([x,y])
        self.assertEqual(result["active"],1)
        self.assertEqual(result["methods"]["omit"]["failures"],1)
        self.assertEqual(result["methods"]["integer"]["pooled"],.0025)
        for bad in (dict(x,algorithm_l2=.002),dict(y,hits=1),dict(x,invalid=2)):
            with self.assertRaises(AssertionError):
                omit.aggregate([bad])


class ControlRuns(unittest.TestCase):
    def setUp(self):
        self.old=dict(board="a",version="v",n=9,mode="FULL_DECODE_ONLY",
                      request="q",source="run1")
        self.new=dict(self.old,source="run2",seconds=[[3.,1.,4.]]*9,
                      medians=dict(zip(runs.METRICS,[3.,1.,4.])))

    def test_only_pinned_drain_predates_early_readback(self):
        d = dict(policy=29, per_layer=[[1]*4 for _ in range(48)])
        sweep.check_dispatch("drain", d)
        sweep.check_dispatch("early-flags", dict(d, guard_overlap=1))
        with self.assertRaises((AssertionError, KeyError)):
            sweep.check_dispatch("early-flags", d)
        for tag, data in [("drain", dict(d, guard_overlap=1)),
                          ("early-flags", dict(d, guard_overlap=0)),
                          ("early-flags0", dict(d, guard_overlap=1, policy=24))]:
            with self.assertRaises(AssertionError):
                sweep.check_dispatch(tag, data)

    def test_reversed_order_requires_distinct_nonoverlapping_processes(self):
        self.assertEqual(sweep.ORDER, sweep.ORDER[::-1])
        rows = [dict(source=f"{i:064x}", index=i, label=k, started_s=i*10, finished_s=i*10+8)
                for i, k in enumerate(sweep.ORDER)]
        sweep.positions(rows)
        for bad in (dict(source=rows[0]["source"]), dict(index=1), dict(label="w8a8"),
                    dict(started_s=107), dict(finished_s=110)):
            with self.assertRaises(AssertionError):
                sweep.positions(rows[:-1] + [dict(rows[-1], **bad)])
        with self.assertRaises(AssertionError):
            sweep.positions(rows[:6])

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

    def test_readback_comparison_requires_balanced_order_and_real_copies(self):
        data=[]
        for j in range(24):
            rows=[dict(early=b,async_copies=[48*b]*4,correct=True,first="f"*64,
                       repairs=[1]*4,tokens="c"*64,seconds=[3-.005*b,1,4-.005*b])
                  for b in guard_switch.assignment(j)]
            data.append(dict(meta=dict(domain="d",shard=j//4,input_hash=str(j)),arms=rows))
        r=guard_switch.compute(data)
        self.assertEqual(r["equal"]["tokens"],96)
        self.assertAlmostEqual(r["saved_ms"]["wall_s"]["mean"],5)
        data[0]["arms"][4]["async_copies"][2]=47
        with self.assertRaises(AssertionError):
            guard_switch.compute(data)
        data[0]["arms"][4]["async_copies"][2]=48
        data[0]["arms"][4]["early"]=0
        with self.assertRaises(AssertionError):
            guard_switch.compute(data)

    def test_refit_comparison_separates_code_and_interval(self):
        t=refit_compare.TAGS
        a=dict(board="a",version="1",source="one",k640="p127",
               pv_dispatch=dict(policy=29,per_layer=[1],targeted=8))
        b=dict(a,source="two",k640="p192")
        c=dict(b,source="three",pv_dispatch=dict(b["pv_dispatch"],policy=32,per_layer=[2]))
        sa=dict(zip(t,[a,b,c]))
        measurement=dict(repairs=[],digest="x",correct=True)
        d=dict(sources=sa,observations=[dict(meta="s",measurements=dict.fromkeys(t,measurement))])
        prior=copy.deepcopy(d)
        for src in prior["sources"].values():
            src["board"]="b"
        w=dict(policy=32,untimed=True,board="a",binary="p192",timed_source="three",
               requests=384,per_request=[dict(max_l2=.005,above=0)]*384,
               all=dict(rows=384*96,over_budget=0,max_l2=.005,requests_above=0))
        with patch.object(refit_compare,"summarize",lambda data,primary:{}):
            self.assertEqual(refit_compare.check(d,prior,w)["repeat"][t[0]]["digest"],1)
            for change in (dict(board="b"),dict(k640="p127"),
                           dict(pv_dispatch=dict(c["pv_dispatch"],targeted=4))):
                broken=dict(d,sources=dict(sa,refit192=dict(c,**change)))
                with self.subTest(change=change),self.assertRaises(AssertionError):
                    refit_compare.check(broken,prior,w)

    def test_panel_fit_does_not_use_the_policy_or_the_held_out_layer(self):
        records=[]
        for j in range(48):
            cap=(j%6)*4
            windows={"127":[0,cap,0,0],"all":[24]*4,
                     "balanced":[cap//4]*4,"concentrated":[cap,0,0,0]}
            times={t:13.-sum(v)*.01 for t,v in windows.items()}
            records.append(dict(index=96+j,panels=windows,ms=dict(times,zero=13.)))
        p=window_model.predict(records)[7]
        self.assertAlmostEqual(p["joint_us"],40.)
        for i,r in enumerate(records):
            r["ms"]["127"]+=1.
            if i%4==3:
                r["ms"]["all"]-=5.
                r["ms"]["balanced"]-=2.
        t=window_model.predict(records)[7]
        for k in ("joint_us","count_us","max_slope_us"):
            self.assertEqual(p[k],t[k])
        self.assertNotEqual(p["observed_us"],t["observed_us"])
