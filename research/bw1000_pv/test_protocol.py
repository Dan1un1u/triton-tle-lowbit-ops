"""Offline protocol tests. Run with Python 3.10+ from this directory."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from events import summarize
from numerics import combine
from risk import CLIP_BUDGET, FRONT, first_layers, report, target, width
from runner import REPLAY, ROOT, SHELL_HASH, capture_space, check_cases, sha
from stage import verify
from workflow import cli, plan

EVIDENCE = Path(__file__).resolve().parent / "evidence"


class Protocol(unittest.TestCase):
    def test_heldout_ranges(self):
        from types import SimpleNamespace
        from unseen import panel_rows, PROTOCOLS, SEAL, SEAL2
        b=SimpleNamespace(key=lambda *x:x[-1])
        f=SimpleNamespace(select=lambda pool,name:(pool[:2],pool[2:4],None),
                          normalize=lambda text:text.strip().casefold())
        pool=[(i,str(i)) for i in range(12)]
        pool[4]=(4," 2 ")
        self.assertEqual(panel_rows(pool,"hotpot",3,b,f,1),pool[5:8])
        self.assertEqual(panel_rows(pool,"hotpot",3,b,f,2),pool[8:11])
        self.assertNotEqual(PROTOCOLS[SEAL],PROTOCOLS[SEAL2])
        with self.assertRaises(ValueError):
            panel_rows(pool,"hotpot",4,b,f,2)

    def test_decode_epilogue_binding(self):
        from bridge_check import bound
        live=dict(shadow=False,calls=48,mode=26,tree=2,library="a"*64)
        tail=dict(live,shadow=True,verified=True,changes=[0]*6,rows_by_layer=[[0]*3]*48,
                  rows=6096,l2=[0.]*3,worst_l2=[0.]*3)
        proof=dict(bus="board",attention="obj",steps=6096,replays=127,verified=True,wave_tail=tail)
        fields=dict(bus="board",binary="obj",plan={},expected={"tail"})
        self.assertEqual(bound({"wave_tail":live},proof,**fields),{"wave_tail":live})
        for change in (dict(library="c"*64),dict(tree=3),dict(calls=1),dict(shadow=True)):
            with self.assertRaises(AssertionError):
                bound({"wave_tail":dict(live,**change)},proof,**fields)
        with self.assertRaises(AssertionError):
            bound({},proof,**fields)
        tail["changes"][1]=1
        with self.assertRaises(AssertionError):
            bound({"wave_tail":live},proof,**fields)

    def test_complete_qkv_rpc_preserves_keys_and_requires_every_pair(self):
        import json
        import qkv_study
        folder = EVIDENCE.parent / "next_evidence/s221qkvpartial"
        def read(name):
            return json.loads((folder/(name+".json")).read_bytes())
        x,base,new=map(read,("qkv_unfinished","qkv_control","joint"))
        base["producer"]={int(k):v for k,v in base["producer"].items()}
        first=x["samples"][0]["audit"]["producer"]
        first["binary"]={int(k):v for k,v in first["binary"].items()}
        with self.assertRaises(AssertionError):
            qkv_study.validate(x,base,new)
        self.assertEqual(qkv_study.paired_records(x,base,new),read("offline_pairs"))
        trial=dict(x,complete=True)
        self.assertEqual(qkv_study.validate(trial,base,new),read("offline_pairs"))
        with self.assertRaises(AssertionError):
            qkv_study.validate(dict(trial,samples=x["samples"][:-1]),base,new)
        base["producer"][1]["sha256"]="mismatched"
        with self.assertRaises(AssertionError):
            qkv_study.validate(trial,base,new)

    def test_same_build_disjoint_outputs(self):
        import tempfile
        import next_run
        from qualification import aligned, ROSTER, sensitivity
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            flags = ["--root",base,"--cases",base,"--gpu","mock","--arm","panel",
                     "--policy","guarded","--gate","pack4_kn","--rank-gate","87","--page","flip8",
                     "--qkv-layout","q32_vec2_rcp","--o-rows","--matched-controls","--holdout-subdir"]
            def design(*args):
                return next_run.design(next_run.parser().parse_args(flags+list(args)))
            with self.assertRaises(ValueError):
                design("--steps","candidate")
            with self.assertRaises(ValueError):
                design("--panel",base,"--steps","prepare","candidate")
            plan,outputs=design("--panel",base,"--steps","candidate","v1119","native","bf16","frozen","score")
            self.assertEqual({x.parent for x in outputs},{root/"holdout"})
            self.assertIn(str(root/"mvshadow"),plan[0])
            self.assertIn(str(root/"op"),plan[0])
            self.assertIn(f"candidate={root/'holdout/candidate/requests.json'}",plan[-1])
            self.assertTrue(all("--panel" in call for call in plan[:-1]))
        def fake(n):
            return {k:dict(config=dict(bus=7,binary="x"),rows=[dict(request=f"{n}-{i}",shard=i,
                wall_s=5 if k=="bf16" else 2, prefill_s=1,decode_s=1,correct=1) for i in range(6)])
                for k in ROSTER}
        old, new = fake(0), fake(1)
        aligned(old, new)
        self.assertEqual(sensitivity(old)["leave_one_out"]["speed"],[2.5,2.5])
        with self.assertRaises(AssertionError):
            aligned(old, old)
        new["candidate"]["config"]["binary"]="other"
        with self.assertRaises(AssertionError):
            aligned(old, new)

    def test_alternate_cut_only_changes_twelve_known_squad_rows(self):
        from next_stage import keep_primary_passages
        rows = [dict(request=str(i),domain="squad" if i<96 else "hotpot") for i in range(384)]
        drop = [str(i) for i in range(12)]
        self.assertEqual(keep_primary_passages(rows, drop),list(range(12,384)))
        for invalid in (drop[:11],drop[:-1]+["0"],drop[:-1]+["96"],drop[:-1]+["unknown"]):
            with self.assertRaises(AssertionError):
                keep_primary_passages(rows, invalid)

    def test_bound_cross_layer_merge(self):
        from system_study import mix_stamp
        import next_run
        live=dict(mode="rowparity",calls=188,final=4,code=dict(sha256="a"*64),verified=True)
        proof=dict(live,mode="shadow",changes=[0,0,0])
        case=dict(mix_reference=proof)
        audit=dict(mix_norm=live,mixer=dict(cols=256,calls=4))
        mix_stamp(case,audit)
        for bad in (dict(live, calls=187), dict(live,code=dict(sha256="b"*64)),None):
            with self.assertRaises(AssertionError):
                mix_stamp(case,dict(audit,mix_norm=bad))
        with self.assertRaises(AssertionError):
            mix_stamp(dict(mix_reference=dict(proof,changes=[0,1,0])),audit)
        import tempfile
        from pathlib import Path
        base=Path(tempfile.gettempdir())
        cmd=["--gpu","d","--root",str(base/"work"),"--cases",str(base/"cases"),
             "--captures",str(base/"f"),"--moe-input",str(base/"moe"),
             "--arm","panel","--page","flip8","--gate","pack4_kn","--matched-controls","--rank-gate","87",
             "--policy","guard43","--qkv-layout","q32_vec2_rcp","--o-rows","--bridge-mix"]
        with self.assertRaises(ValueError):
            next_run.design(next_run.parser().parse_args(cmd+["--steps","candidate"]))
        steps=["fixed","candidate","bridge-shadow","bridge-fixed","bridge-natural"]
        calls,_=next_run.design(next_run.parser().parse_args(
            cmd+["--epilogues","hidden","router","tail","--steps",*steps]))
        self.assertEqual(["--mix-norm" in c for c in calls],[False,False,False,True,True])

    def test_route_observer_has_no_effect_on_timed_requests(self):
        import next_run
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            args=["--gpu","card","--root",str(base/"jobs"),"--cases",str(base/"cases"),
                  "--arm","panel","--page","flip8","--gate","pack4_kn","--rank-gate","87",
                  "--policy","guard43","--qkv-layout","q32_vec2_rcp","--o-rows"]
            def plan(options):
                return next_run.design(next_run.parser().parse_args(args+options+[
                    "--steps","candidate","router-watch"]))[0]
            a,b=plan([])
            self.assertNotIn("--router-watch",a)
            self.assertNotIn("--norm-router",b)
            self.assertIn("--router-watch",b)
            self.assertIn("--page-proof",b)
            self.assertIn("--mv-proof",b)
            with self.assertRaises(ValueError):
                plan(["--panel",str(base/"sealed"),"--holdout-subdir"])

    def test_route_observer_events(self):
        import router_watch
        h="a"*64
        row=dict(response=h, replays=127,calls=192,forced=0,rows=6096,elements=780288,
                 changed_outputs=[0]*4,logits_l2=1.e-5,max_row_l2=1.e-4,weight_l2=0.,
                 equal_reference_boundary=311,logits_changed=4,any_change=4,rank_order=1,
                 membership=1,selected_logit_changes=0,weight_changes=0,events=[[7,1,1,0,0]])
        data=dict(diagnostic=True,complete=True,shards=list(range(6)),binary=h,
                  rows=[dict(row,shard=i//64,index=i%64,request=f"{i:064x}") for i in range(384)])
        router_watch.validate(data)
        for bad in [dict(membership=0),dict(events=[[6096,1,1,0,0]]),dict(changed_outputs=[0,1,0,0])]:
            with self.assertRaises(AssertionError):
                router_watch.validate(dict(data,rows=[dict(data["rows"][0],**bad),*data["rows"][1:]]))

    def test_distinguish_decode_tail_from_attention_library(self):
        from next_check import attention_binary
        items = dict(tail_isa={"binary":"a"*64},wave_tail={"library":"a"*64},
                     solo={"binary":"b"*64},both={"binary":"b"*64})
        self.assertEqual(attention_binary(items), "b"*64)
        for k in ("solo", "tail_isa"):
            with self.assertRaises(AssertionError):
                attention_binary({**items, k:{"binary":"c"*64}})

    def test_decode_tail_bound_to_current_op(self):
        import tempfile
        import next_run
        with tempfile.TemporaryDirectory() as tmp:
            args=["--root",tmp,"--cases",tmp,"--gpu","mock","--arm","panel","--policy","guard43",
                  "--gate","pack4_kn","--rank-gate","87","--page","flip8","--matched-controls",
                  "--qkv-layout","q32_vec2_rcp","--o-rows","--steps","tail-probe","fixed","bridge-shadow",
                  "bridge-fixed","candidate","bridge-natural","--epilogues","tail"]
            calls,_=next_run.design(next_run.parser().parse_args(args))
            self.assertEqual(len(calls),8)
            self.assertEqual(calls[0][-1],"tail-build")
            self.assertIn("--tail",calls[1])
            self.assertEqual(calls[2][-1],"tail-wave")
            self.assertEqual(Path(calls[2][calls[2].index("--inputs")+1]).name,"gemv-input")
            for j,cmd in enumerate(calls):
                self.assertEqual("--wave-tail" in cmd,j in (4,5,7))
                self.assertEqual("--tail-op" in cmd,j in (4,5,7))

    def test_bridge_graph_does_not_rewrite_controls(self):
        import tempfile
        import next_run
        with tempfile.TemporaryDirectory() as tmp:
            args=["--root",tmp,"--cases",tmp,"--gpu","mock","--arm","panel","--policy","guard43",
                  "--gate","pack4_kn","--rank-gate","87","--page","flip8","--matched-controls",
                  "--qkv-layout","q32_vec2_rcp","--o-rows","--steps","fixed","bridge-shadow",
                  "bridge-fixed","candidate","bridge-natural","v1119","native","bf16","frozen"]
            def plans(*modes):
                a=next_run.parser().parse_args(args+(["--epilogues",*modes] if modes else []))
                return next_run.design(a)[0]
            with self.assertRaises(ValueError):
                plans()
            with self.assertRaises(ValueError):
                plans("router","router")
            for mix in [("router",),("hidden","router")]:
                calls=plans(*mix)
                self.assertEqual(len(calls),9)
                for i,cmd in enumerate(calls):
                    self.assertEqual("--norm-router" in cmd,i in (1,2,4))
                    self.assertEqual("--hidden-qkv" in cmd,"hidden" in mix and i in (1,2,4))
                    self.assertEqual("--mv-shadow" in cmd,i==1)
                    if i in (0,2,3,4):
                        for flag in ("--mv-proof","--page-proof"):
                            expected="bridge-shadow" if i in (2,4) else "mvshadow"
                            self.assertEqual(Path(cmd[cmd.index(flag)+1]).name,expected)

    def test_contiguous_time_windows_keep_pairs_and_all_outputs(self):
        import next_tables as nt
        root=Path(__file__).parent/"next_evidence"/"s210suite"
        info=nt.read(root/"summary.json")
        arms={k:nt.read(root/(k+".json")) for k in ("split","candidate")}
        rows=list(nt.time_order(arms,nt.LABELS,"candidate"))
        self.assertTrue(any("384/384" in r for r in rows))
        self.assertTrue(any("P50" in r for r in nt.describe(info,nt.LABELS,"candidate")))
        arms["split"]["rows"].reverse()
        with self.assertRaises(AssertionError):
            list(nt.time_order(arms,nt.LABELS,"candidate"))

    def test_phase_budget_matches_wall_and_actual_graph(self):
        import phase_budget
        import xml.etree.ElementTree as ET
        folder=Path(__file__).parent/"next_evidence"
        budgets=phase_budget.compare(folder/"s266fixed",folder/"s266bridge")
        self.assertEqual([b["nodes"] for b in budgets],[579,531])
        for b,g in zip(budgets,("s266fixed","s266bridge")):
            raw=phase_budget.read(folder/g,"activity")
            for part in ("prefill","decode"):
                self.assertAlmostEqual(sum(b[part].values()),raw["phases"][part]["wall_ms"])
                self.assertGreaterEqual(min(b[part].values()),0)
        ET.fromstring(phase_budget.svg(budgets,("front & end","<check>")))
        with self.assertRaises(AssertionError):
            phase_budget.compare(folder/"s266fixed",folder/"s259hidden")

    def test_bridge_snapshot_is_bound_to_actual_fused_proof_and_capture(self):
        import tempfile
        import next_check
        import next_run
        import json
        with tempfile.TemporaryDirectory() as root:
            args=["--root",root,"--cases",root,"--gpu","mock","--arm","panel","--policy","guard43",
                  "--gate","pack4_kn","--rank-gate","87","--page","flip8","--matched-controls",
                  "--qkv-layout","dpp16","--o-rows","--epilogues","hidden","router","tail",
                  "--bridge-mix","--cohort-cases","2","5","--cohort-layers","43",
                  "--steps","bridge-live","bridge-cohort"]
            plans,_=next_run.design(next_run.parser().parse_args(args))
            self.assertEqual(len(plans),4)
            fused,_=next_run.design(next_run.parser().parse_args(["--bridge-o",*args]))
            for cmd in fused[::2]:
                self.assertIn("--o-direct",cmd)
            for cmd in plans[::2]:
                for flag in ("--hidden-qkv","--norm-router","--wave-tail","--mix-norm","dpp16"):
                    self.assertIn(flag,cmd)
                for flag in ("--mv-proof","--page-proof"):
                    self.assertEqual(Path(cmd[cmd.index(flag)+1]).name,"bridge-shadow")
            with self.assertRaises(ValueError):
                next_run.design(next_run.parser().parse_args(args+["live"]))
        path=Path(__file__).parent/"next_evidence"/"s266bridge"/"solo.json"
        run=json.loads(path.read_bytes())
        snap={k:run[k] for k in ("stage","binary","dataflow")}
        sample=run["samples"][0]["audit"]
        snap.update(board=run["dispatch"]["pci_bus_id"],audit=dict(sample))
        next_check.same_graph_capture(snap,run)
        for k in ("producer","norm_router","decode_mv","mixer"):
            with self.assertRaises(AssertionError):
                next_check.same_graph_capture(dict(snap,audit={**sample,k:None}),run)

    def test_prefill_qkv_scope(self):
        import tempfile
        import next_run
        with tempfile.TemporaryDirectory() as root:
            args=["--root",root,"--cases",root,"--gpu","mock","--arm","panel","--policy","guarded",
                  "--gate","pack4_kn","--rank-gate","87","--page","serial","--matched-controls",
                  "--steps","qkv-cross","candidate","v1119","native","bf16","frozen"]
            with self.assertRaises(ValueError):
                next_run.design(next_run.parser().parse_args(args))
            opts=next_run.parser().parse_args(args+["--qkv-layout","q32_vec2_rcp"])
            plans,_=next_run.design(opts)
            for i,cmd in enumerate(plans):
                self.assertEqual("--qkv-cross" in cmd,i==0)
                self.assertEqual("q32_vec2_rcp" in cmd,i<2)
                self.assertEqual("87" in cmd,i<2)

            import qkv_study
            self.assertEqual(qkv_study.reference_layout("dpp16"),"q32_vec2_rcp")
            self.assertEqual(qkv_study.reference_layout("q32_vec2_rcp"),"round")
            with self.assertRaises(ValueError):
                next_run.design(next_run.parser().parse_args(args+["--qkv-layout","dpp16"]))
            plans,_=next_run.design(next_run.parser().parse_args(args+["--qkv-layout","dpp16","--o-rows"]))
            for i,cmd in enumerate(plans):
                self.assertEqual("dpp16" in cmd,i<2)
                self.assertEqual("--o-rows" in cmd,i<2)

    def test_rows_and_page_interaction_uses_independent_capture_proofs(self):
        from flow_repeat import derive,field,ARMS
        r=Path("decode-factorial").resolve()
        base=["model","--page-op",str(r/"pages"),"--mv-op",str(r/"dot"),"--verified",str(r/"op"),
              "--decode-pages","flip8","--mv-gate","87","--o-rows","--solo"]
        shadow=[*base,"--out",str(r/"mvshadow"),"--page-shadow","--mv-shadow"]
        fixed=[*base,"--out",str(r/"fixed"),"--page-proof",str(r/"mvshadow"),
               "--mv-proof",str(r/"mvshadow"),"--timeline"]
        cmds=[["--out",str(r/"dot")],shadow,fixed]
        jobs=derive(cmds,r,list(ARMS),("mvshadow","fixed"))
        self.assertEqual(len(jobs),8)
        for (label,(page,flag)),scan,time in zip(ARMS.items(),jobs[::2],jobs[1::2],strict=True):
            self.assertEqual(field(time,"--page-proof"),field(scan,"--out"))
            self.assertEqual(field(time,"--mv-proof"),str(r/("flow-"+label)/"mvshadow"))
            self.assertEqual(field(time,"--decode-pages"),page)
            self.assertEqual("--o-rows" in time,flag)
        with self.assertRaises(ValueError):
            derive(cmds,r,["plain","plain"],["fixed"])

    def test_rank_repeat_keeps_the_real_graph_proofs(self):
        import rank_repeat
        r = Path("tests-rank").resolve()
        prefix = ["runner","--out"]
        joint = [*prefix,str(r/"candidate"),"stage","--mv-gate","87",
                 "--mv-proof",str(r/"mvshadow"),"--page-proof",str(r/"mvshadow"),"--producer","both"]
        ref = [*prefix,str(r/"v1119"),"stage","--variant","1119"]
        a,b,c = rank_repeat.requests([joint,ref],r,["split","candidate","v1119"])
        self.assertEqual(a[5],"53")
        self.assertEqual(a.count(str(r/"control-shadow")),2)
        self.assertEqual(b.count(str(r/"mvshadow")),2)
        self.assertEqual(b[5],"87")
        self.assertEqual(c,ref)
        with self.assertRaises(ValueError):
            rank_repeat.requests([a,ref],r,["split","candidate","v1119"])

    def test_qkv_traffic_sign_bounds(self):
        from qkv_traffic import bounds
        self.assertEqual(bounds(range(31)), [9,21])
        self.assertEqual(bounds(range(29)), [8,20])
        with self.assertRaises(ValueError):
            bounds([1,2,3])

    def test_suffix_cost_is_triangular(self):
        import itertools
        from head_report import tile_work, work_bounds
        cases = [dict(variant=1153,keys=32768,shift=[32768-256-i*128 for i in (1,2,3)]+[65536])]
        self.assertEqual(tile_work(cases)["extra"], 80)
        self.assertEqual(work_bounds(0,0), (0,0))
        for heads in (1,2,3,4):
            groups = {}
            for widths in itertools.product(range(1,5),repeat=heads):
                groups.setdefault(sum(widths),[]).append(sum(4*i*(i+1) for i in widths))
            for size, values in groups.items():
                self.assertEqual(work_bounds(heads,size,4),(min(values),max(values)))

    def test_head_report_keeps_strict_threshold_and_worst_case(self):
        from head_report import tails
        stats=tails([dict(layer=6, l2=.01),dict(layer=4, l2=.003)])
        self.assertEqual(stats["at_or_above_1pct"],1)
        self.assertEqual(stats["max"]["layer"],6)
        self.assertEqual(stats["p50"],.003)
        with self.assertRaises(AssertionError):
            tails([dict(layer=0,l2=float("nan"))])

    def test_next_recipes_keep_proofs_and_natural_arms_separate(self):
        import next_run as n
        import prefill_rules as pf
        private = str(ROOT.parent / "private-fixtures")
        common = ["--gpu","dynamic-node","--root",private,"--cases",private+"/cases"]
        for branch in n.ARMS:
            a = n.parser().parse_args(common+["--arm",branch,"--steps","prepare","candidate","score","--plan"])
            calls, dirs = n.design(a)
            self.assertEqual(len(dirs),len(set(dirs)))
            final = calls[-2]
            self.assertIn("stage",final)
            self.assertNotIn("--solo",final)
            self.assertIn("--route-proof",final)
            self.assertIn("--moe-proof",final)
            self.assertEqual(final[final.index("--variant")+1],"1175" if branch=="float" else "1153")
            self.assertEqual("--mv-proof" in final,branch!="n120")
            self.assertEqual("--prefill-map" in final,branch in ("joint","panel"))
            self.assertNotIn("--shards",final)
            self.assertTrue(all(x not in final for x in ("--page-shadow","--mv-shadow","--capture-to")))
        self.assertEqual(pf.plan(n.JOINT)[0]["counts"],{"1184":6,"1202":4,"1203":4,"1209":146,"1153":32})

    def test_same_graph_pages_and_gate_are_both_audited_on_panels(self):
        import next_run as n
        root = str(ROOT.parent / "private-fixtures")
        for label in n.POLICIES:
            args = n.parser().parse_args(["--gpu","free","--root",root,"--cases",root+"/cases",
                "--arm","panel","--page","serial","--policy",label,"--steps","prepare","candidate"])
            cmds,_ = n.design(args)
            shadow, = [cmd for cmd in cmds if "--mv-shadow" in cmd]
            self.assertIn("--page-shadow",shadow)
            op, = [cmd for cmd in cmds if "op" in cmd]
            self.assertTrue({t.split("/")[0] for t in n.POLICIES[label]}.issubset(op))
            for cmd in (cmds[-1],shadow):
                self.assertIn("1153/256/p16n",cmd)
                self.assertEqual(cmd[cmd.index("--mv-gate")+1],"53")
            self.assertEqual(cmds[-1][cmds[-1].index("--page-proof")+1],
                             cmds[-1][cmds[-1].index("--mv-proof")+1])
            self.assertNotIn("--prefill-map",shadow)
            args.arm="joint"
            with self.assertRaises(ValueError):
                n.design(args)

    def test_row_down_respects_digit_and_weight_paths(self):
        import next_run as n
        from panel_contract import validate, verify_live
        root = str((ROOT.parent / "down-ab").resolve())
        args = n.parser().parse_args(["--gpu","mock","--root",root,"--cases",root+"/cases",
            "--arm","panel","--policy","guard43","--gate","pack4_kn","--rank-gate","87",
            "--page","flip8","--o-rows","--qkv-layout","q32_vec2_rcp","--down","cd_base",
            "--steps","prepare","fixed","down-cross","candidate"])
        cmds,_ = n.design(args)
        full = "1153/256/pack4_kn/cd_base"
        self.assertTrue(all(full in cmd for cmd in cmds if "--dataflow" in cmd and "trace" not in cmd))
        self.assertIn("1153/256/square", next(cmd for cmd in cmds if "trace" in cmd))
        self.assertIn("--down-cross",cmds[-2])
        self.assertIn("cd_base_mix",next(cmd for cmd in cmds if "--variants" in cmd and "moe" in cmd))
        self.assertEqual(validate(87,full),"pack4_kn")
        for invalid in ("cd_block4","cd_panel","cd_base/cd_base","d_square"):
            with self.assertRaises(ValueError):
                validate(87,full.replace("cd_base",invalid))
        for bad in ("p16n","square"):
            with self.assertRaises(ValueError):
                validate(87,full.replace("pack4_kn",bad))
        view = dict(panel=[16,64],arm="p16n",inverse_exact=48,resident_bytes=48*128*1536*2048,captures=48)
        names=["pack4_kn","cd_base"]
        verify_live(view,dict.fromkeys(names,192),names[0],names=names)
        with self.assertRaises(ValueError):
            verify_live(view,{names[0]:192,names[1]:191},names[0],names=names)
        args.down = None
        with self.assertRaises(ValueError):
            n.design(args)

    def test_guard43_changes_just_two_sites_and_reuses_all_proofs(self):
        import next_run as n
        from guard_repeat import derive
        from flow_repeat import field
        root = (ROOT.parent / "bw-guard").resolve()
        args = n.parser().parse_args(["--gpu", "mock", "--root", str(root), "--cases", str(root/"cases"),
            "--arm", "panel", "--policy", "guarded", "--matched-controls", "--gate", "pack4_kn",
            "--rank-gate", "87", "--page", "flip8", "--o-rows", "--qkv-layout", "q32_vec2_rcp",
            "--steps", "fixed", "candidate"])
        raw, _ = n.design(args)
        args.policy = "guard43"
        guarded, _ = n.design(args)
        for old, new in zip(raw, guarded):
            actual = derive(old, root)
            dest = Path(field(new,"--out"))
            new[new.index("--out")+1] = str(root / ("guard-" + dest.name))
            self.assertEqual(actual, new)
            with self.assertRaises(ValueError):
                derive([*old, "--panel", "test"], root)
            with self.assertRaises(ValueError):
                derive([word.replace("1213/all/1,42", "1213/all/1") for word in old], root)
            with self.assertRaises(ValueError):
                derive([word.replace("mvshadow", "different") for word in old], root)

    def test_guarded_layers_and_development_set_are_explicit(self):
        import next_run as n
        from prefill_rules import plan,validated
        before=validated(plan(n.POLICIES["issue"])[0])
        expected={site:{0:1215,42:1213}.get(site[1],v) for site,v in before.items()}
        assert sum(x==1246 for x in expected.values())==142
        self.assertEqual(expected,validated(plan(n.POLICIES["guarded"])[0]))
        path=str(ROOT.parent/"scratch")
        a=n.parser().parse_args(["--root",path,"--cases",path+"/cases","--gpu","free",
             "--arm","panel","--gate","pack4_kn","--policy","guarded","--page","serial",
             "--steps","cohort","--cohort-layers","0","1","42","--cohort-cases","3","12"])
        commands,_=n.design(a)
        self.assertIn("3,12",commands[0])
        self.assertIn("0,1,42",commands[0])
        self.assertIn("livecheck",commands[-1])
        a.cohort_cases=[12,12]
        with self.assertRaises(ValueError):
            n.design(a)
        a.cohort_cases=[3,12]
        a.panel=ROOT.parent/"reserved"
        with self.assertRaises(ValueError):
            n.design(a)

    def test_pv_group_order_separates_late_restore_from_packing(self):
        from linked_isa import pv_bundle_order,MM_I
        fma="v_pk_fma_f32 v0, v1, v2, v3"
        rows=[MM_I]*64+[fma]*4+[MM_I]*15+[fma]+[MM_I,fma,fma,"s_waitcnt lgkmcnt(0)"]+[MM_I]*4+[fma]
        metric=pv_bundle_order(list(enumerate(rows)))
        self.assertEqual(metric,dict(packed=[[16,2],[20,1]],waits=[[16,1]]))

    def test_replay_only_pressure_is_not_a_model_plan(self):
        from prefill_rules import plan
        for label in (*range(1239,1245), *range(1250,1259)):
            with self.assertRaises(ValueError):
                plan([f"{label}/32768/47"])

    def test_matched_experiments_keep_guards_and_graph_fixed(self):
        import next_run as n
        from panel_study import LADDER,hot_versions
        from prefill_rules import plan,validated
        root=str(ROOT.parent/"scratch")
        args=n.parser().parse_args(["--root",root,"--cases",root+"/cases","--gpu","free",
                 "--arm","panel","--gate","pack4_kn","--policy","carry","--page","serial",
                 "--steps","prepare","pv-cross","fp-panel","candidate"])
        with self.assertRaises(ValueError):
            n.design(args)
        args.matched_controls=True
        cmds,_=n.design(args)
        self.assertTrue(any("-DPV_FAMILY=189" in c for c in cmds))
        proof=next(c for c in cmds if "--variants" in c and "op" in c)
        for v in LADDER:
            self.assertIn(str(v),proof)
        self.assertIn("--pv-cross",cmds[-4])
        self.assertIn("--mv-shadow",cmds[-3])
        self.assertIn("--page-shadow",cmds[-3])
        self.assertEqual(cmds[-3][cmds[-3].index("--variant")+1],"1232")
        self.assertIn("fp-shadow",str(cmds[-2]))
        self.assertNotIn("fp-shadow",str(cmds[-1]))
        self.assertIn("1232/256/pack4_kn",cmds[-2])
        self.assertNotIn("--prefill-map",cmds[-2])
        for c in cmds[-3:]:
            self.assertEqual(c[c.index("--mv-gate")+1],"53")
            self.assertEqual(c[c.index("--decode-pages")+1],"serial")
        recipe,_=plan(n.POLICIES["carry"])
        base=validated(recipe)
        for v in LADDER:
            other=validated(hot_versions(recipe,v))
            self.assertEqual(other,{site:v if t==1229 else t for site,t in base.items()})

    def test_issue_crossover_keeps_protection_sites_identical(self):
        from next_run import POLICIES
        from prefill_rules import plan,validated
        from panel_study import ISSUE,hot_versions
        recipe=plan(POLICIES["issue"])[0]
        control=plan(POLICIES["carry"])[0]
        base=validated(control)
        self.assertEqual(recipe["counts"]["1246"],146)
        for i in ISSUE:
            other=validated(hot_versions(recipe,i))
            self.assertEqual(other,{key:i if x==1229 else x for key,x in base.items()})

    def test_natural_pv_pair_matches_sites_and_decode(self):
        import next_run as n
        from prefill_rules import plan,validated
        root=str(ROOT.parent/"scratch")
        args=n.parser().parse_args(["--root",root,"--cases",root+"/cases","--gpu","free",
             "--arm","panel","--gate","pack4_kn","--policy","issue","--page","serial",
             "--rank-gate","87","--matched-controls","--steps","prepare","fp-panel",
             "fp-sites","p127-sites","candidate"])
        cmds,_=n.design(args)
        self.assertTrue(any("-DPV_FAMILY=195" in c for c in cmds))
        self.assertIn("1232/256/pack4_kn",cmds[-4])
        self.assertNotIn("--prefill-map",cmds[-4])
        base=validated(plan(n.POLICIES["issue"])[0])
        for cmd in cmds[-4:]:
            self.assertEqual(cmd[cmd.index("--mv-gate")+1],"87")
            self.assertEqual(cmd[cmd.index("--decode-pages")+1],"serial")
        for cmd,v in zip(cmds[-3:],(1232,1233,1246),strict=True):
            at=cmd.index("--prefill-map")+1
            other=validated(plan(cmd[at:at+len(n.POLICIES["issue"])])[0])
            self.assertEqual(other,{key:v if x==1246 else x for key,x in base.items()})
        args.steps=["pv-cross"]
        with self.assertRaises(ValueError):
            n.design(args)

    def test_next_recipe_seal_does_not_change_qkv_samples(self):
        import next_run as n
        root = str(ROOT.parent / "private-fixtures")
        a = n.parser().parse_args(["--gpu","dynamic-node","--root",root,"--cases",root+"/cases",
            "--panel",root+"/sealed","--arm","joint","--steps","prepare","bf16","native","v1119","candidate"])
        calls,_=n.design(a)
        self.assertEqual([c.count("--panel") for c in calls], [0]*(len(calls)-4)+[1]*4)
        a.page="serial"
        cmds,_=n.design(a)
        self.assertEqual(sum("serial" in c for c in cmds),4)
        a.steps=["prepare","op"]
        with self.assertRaises(ValueError):
            n.design(a)
        a.steps=["live"]
        a.arm="float"
        with self.assertRaises(ValueError):
            n.design(a)
        a.root=ROOT
        with self.assertRaises(ValueError):
            n.design(a)

    def test_shared_probe_accumulates_signed_bytes_for_only_the_common_grid(self):
        import struct
        from risk import SHARED_PROBE
        self.assertLess(32768*127*127, 1<<30)
        for v,(power,carry) in SHARED_PROBE.items():
            self.assertEqual((power,not carry), SHARED_PROBE[v^1])
            for sign in (1,-1):
                for i in range(256):
                    signal = i/128 * 2.**(-power)
                    for growth in (1.,1.5):
                        z = min(1.,signal*growth*2**power)
                        w = struct.pack("<f", 12582912 + (sign if carry else 1)*127*z)
                        code = struct.unpack("b",w[:1])[0]
                        self.assertEqual(code*sign*(1 if carry else sign),round(127*z))

    def test_pair_carry_uses_all_but_65280_units_of_exact_biased_range(self):
        import struct
        from risk import PAIR_PROBE
        self.assertEqual(set(PAIR_PROBE),{1290,1291,1292})
        self.assertEqual((1<<22)-256*127**2,65280)
        for i in range(257):
            for sign in (-1,1):
                prod = i*127**2*sign
                bits = struct.pack("<I", 0x4b400000 + prod)
                self.assertEqual(struct.unpack("<f",bits)[0]-12582912., prod)
        # The signed operands on the second panel are both inverted.
        for q in range(128):
            for v in (-127,-1,0,1,127):
                self.assertEqual(q*v,(-q)*(-v))

    def test_query_order_always_covers_each_head_row_once(self):
        from risk import STRIPES
        expected = {(h,r) for h in range(4) for r in range(512)}
        for width, mirror in STRIPES.values():
            rows = [(head % 4, i if head & 4 else 511-i)
                    for k in range((256 if mirror else 512)//width)
                    for head in range(8 if mirror else 4)
                    for i in range(k*width,(k+1)*width)]
            self.assertEqual(len(rows),2048)
            self.assertEqual(set(rows),expected)

    def test_full_range_matrix_schedule_stays_diagnostic(self):
        from risk import RANGE_ALARM, BOUNDED, CLIP_BUDGET, FRONT
        from prefill_rules import plan
        for v in range(1315,1319):
            self.assertNotIn(v,BOUNDED)
            self.assertNotIn(v,RANGE_ALARM)
            self.assertEqual((FRONT[v],CLIP_BUDGET[v]),(FRONT[1153],CLIP_BUDGET[1153]))
            with self.assertRaises(ValueError):
                plan([f"{v}/all/2-11"])

    def test_same_code_diagnostic_half_expansion_is_exact(self):
        import struct
        import risk
        def fp16(w):
            return struct.unpack("<e",struct.pack("<H",w))[0]
        for signed in (False,True):
            for value in range(-127 if signed else 0,128):
                byte=(value&255)^(128 if signed else 0)
                self.assertEqual(fp16(0x6400|byte)+fp16(0xe480 if signed else 0xe400),value)
        self.assertLess(128*127*127,2**22)
        for v in risk.SAME_CODES:
            self.assertIn(v,risk.BOUNDED)
            self.assertEqual(risk.RANGE_ALARM[v],risk.RANGE_ALARM[1246])
            self.assertEqual(risk.CLIP_BUDGET[v],risk.CLIP_BUDGET[1246])

    def test_causal_range_selection_uses_one_mask_and_an_emergency_cut(self):
        from risk import RANGE_ALARM, BOUNDED, CLIP_BUDGET, FRONT, SHARED_PROBE, PAIR_PROBE
        import prefill_rules as pf
        for v,alarm in RANGE_ALARM.items():
            self.assertEqual(FRONT[v],2048)
            self.assertLessEqual(alarm,min(CLIP_BUDGET[v]))
            self.assertEqual(v in BOUNDED,v!=1221)
            if 1250 <= v <= 1258 or v in SHARED_PROBE or v in PAIR_PROBE or 1305 <= v <= 1307 or 1310 <= v <= 1314 or 1320 <= v <= 1322:
                with self.assertRaises(ValueError):
                    pf.plan([f"{v}/all/2-11","1213/all/1"])
                continue
            rec,flat = pf.plan([f"{v}/all/2-11","1213/all/1"])
            self.assertEqual(flat.count(v),40)
            self.assertEqual(pf.validated(rec)[16384,9],v)

    def test_suffix_gain_rebinds_only_publicly_verified_prefill_variants(self):
        from risk import RECENT_GAIN, BOUNDED, CLIP_BUDGET
        import prefill_rules as pf
        self.assertEqual(RECENT_GAIN,{1218:1.5,1219:1.5,1220:1.25})
        self.assertEqual(RECENT_GAIN.keys() & BOUNDED, {1219,1220})
        for v in RECENT_GAIN:
            self.assertEqual(CLIP_BUDGET[v],(4096,4096))
            cfg, flat = pf.plan([f"{v}/all/2-11", "1213/all/1", "1205/all/0"])
            self.assertEqual(flat.count(v),40)
            self.assertEqual(pf.validated(cfg)[32768,1],1213)
            with self.assertRaises(ValueError):
                pf.plan([f"{v}/all/2-11", "1210/all/1"])

    def test_merged_router_cites_joint_binary_and_dedicated_control(self):
        import next_run as n
        from panel_contract import verify_rank
        route=dict(captured=48,mode="panel-rank",reference="separate",
                   binary=dict(sha256="gate",mode=87,symbol="rank_wave_mv"))
        mv=dict(modes={"gate":87},library="gate",shadow=False,captured={"gate":48})
        verify_rank(route,mv,"separate")
        for bad in ({**route,"reference":"wrong"},{**route,"captured":47},{**route,"mode":"key"}):
            with self.assertRaises(AssertionError):
                verify_rank(bad,mv,"separate")
        path=str(ROOT.parent/"scratch")
        args=n.parser().parse_args(["--gpu","dynamic","--root",path,"--cases",path+"/inputs",
            "--arm","panel","--page","serial","--policy","issue","--gate","pack4_kn","--rank-gate","87",
            "--steps","prepare","fixed","rank-control","candidate"])
        cmds,_=n.design(args)
        self.assertTrue(any("-DBW_ROUTE_DIAG" in c for c in cmds))
        self.assertEqual([c[c.index("--mv-gate")+1] for c in cmds if "--mv-gate" in c],
                         ["87","87","53","53","87"])
        self.assertIn("control-shadow",str(cmds[-2]))
        self.assertNotIn("control-shadow",str(cmds[-1]))

    def test_pair_gate_layout_and_runtime_mode_cannot_diverge(self):
        from panel_contract import validate,verify_live,MV_MODE,LAYOUTS
        self.assertIsNone(validate(5,"1153/256/square"))
        for mode,name in MV_MODE.items():
            self.assertEqual(name,validate(mode,"1153/256/"+name))
            with self.assertRaises(ValueError):
                validate(mode,"1153/256/square")
            with self.assertRaises(ValueError):
                validate(5,"1153/256/"+name)
            view=dict(arm=name,panel=list(LAYOUTS[name]),inverse_exact=48,
                      resident_bytes=48*128*1536*2048,captures=48)
            verify_live(view,{name:192},name)
            with self.assertRaises(ValueError):
                verify_live(view,{name:191},name)
        for mode in (40,50,75,1000):
            with self.assertRaises(ValueError):
                validate(mode,"1153/256/pweight")

    def test_gate_lowering_keeps_storage_and_distinct_proofs(self):
        from panel_contract import validate,verify_live
        import next_run as n
        root=str(ROOT.parent/"private-fixtures")
        for name in ("pack_kn","pack4_kn"):
            arm="1153/256/"+name
            self.assertEqual(validate(53,arm),name)
            view=dict(arm="p16n",panel=[16,64],inverse_exact=48,captures=48,
                      resident_bytes=48*128*1536*2048)
            verify_live(view,{name:192},name)
            with self.assertRaises(ValueError):
                verify_live(view,{"p16n":192},name)
            for mode in (5,52,54,None):
                with self.assertRaises(ValueError):
                    validate(mode,arm)
            args=n.parser().parse_args(["--root",root,"--cases",root+"/cases","--gpu","free",
                "--arm","panel","--gate",name,"--policy","carry","--page","serial",
                "--steps","prepare","fixed","candidate"])
            cmds,_=n.design(args)
            self.assertTrue(any("-DPV_FAMILY=183" in cmd for cmd in cmds))
            self.assertTrue(any("moe" in cmd and name+"_mix" in cmd for cmd in cmds))
            for cmd in cmds[-3:]:
                self.assertIn(arm,cmd)
                self.assertEqual(cmd[cmd.index("--mv-gate")+1],"53")

    def test_wide_local_signed_mmac_seed_is_exact(self):
        import struct
        import risk
        self.assertEqual(risk.WIDE_LOCAL, {1213:(2,),1214:(1,2),1215:(0,1,2,3),
                         1300:(1,),1301:(0,1,2,3),1302:(0,1,2,3),1303:(1,),1304:(2,)})
        self.assertEqual(risk.WIDE_CENTERED, {1305:(0,1,2,3),1306:(1,),1307:(2,)})
        for candidate in risk.WIDE_CENTERED:
            self.assertNotIn(candidate,risk.LOCAL_KV)
            self.assertEqual(risk.RANGE_ALARM[candidate],risk.RANGE_ALARM[1246])
        self.assertLess(128*255*127, 2**22)
        for pv in (0,1,127,128,129,254,255):
            for qv in (-127,-57,0,3,127):
                seed = 0x4b400000 + 128 * (128*qv)
                acc = seed + (pv-128)*(128*qv)
                value = struct.unpack('<f',struct.pack('<I',acc))[0] - 12582912.
                self.assertEqual(value, 128*pv*qv)
        for v,threshold in ((1216,1024),(1217,2048),(1209,4096)):
            self.assertIn(v,risk.BOUNDED)
            self.assertEqual(risk.CLIP_BUDGET[v], (threshold,threshold))

    def test_selective_dispatch_is_disjoint_and_rejects_unchecked_sites(self):
        import prefill_rules as f

        spec = ["1184/8192,16384/0-1,33", "1209/all/2,4"]
        plan, ids = f.plan(spec)
        self.assertEqual(plan["counts"], {"1153":178,"1184":6,"1209":8})
        self.assertEqual([ids[i] for i in (0,33,34,50,129)], [1184,1184,1153,1209,1153])
        self.assertEqual(len(f.validated(plan)),192)
        with self.assertRaises(ValueError):
            f.validated(dict(plan,counts={"1153":192}))
        for recipe in (["1208/all/1"],["1184/8192/0-2","1209/all/2"],
                       ["1184/all/48"],["1209/32000/1"],["1184/8192/4-3"],
                       ["1209/all/all"],["1209/8192/2,2"]):
            with self.assertRaises(ValueError):
                f.plan(recipe)
        arms = (1153,1184,1209)
        proof = dict(verified=True,args=dict(tail=256,variants=arms),tests=[
            dict(keys=n,dtype=dt,tail=256,accuracy={
                str(v):dict(full_matches_ready=True,elements=8192*32*128,same_l2=.0001)
                for v in arms}) for n in f.KEYS for dt in ("fp16","bf16")])
        self.assertEqual(f.validated(plan, proof)[32768,2],1209)
        proof["tests"][-1]["accuracy"]["1209"]["same_l2"]=.01
        with self.assertRaises(ValueError):
            f.validated(plan, proof)

    def test_native_packet_map_and_lanes_are_bijective(self):
        # The producer has 32 real lanes with four consecutive registers.
        # For every F4 packet verify its destination and fully ordered inverse.
        visited=set()
        for c in range(8):
            for lane in range(64):
                h,g=lane%16,lane//16
                if h >= 8:
                    continue
                for i in range(4):
                    addr=4*(c*32+g*8+h)+i
                    pair=((addr//4)%8,(addr//128)*16+(addr//32)%4+4*(addr%4))
                    self.assertEqual(pair,(h,c*16+g+i*4))
                    visited.add(pair)
        self.assertEqual(len(visited),1024)

    def test_next_stage_keeps_boards_and_shards_separate(self):
        from next_stage import CHECKS, GRAPH, PRIMARY, SEAL, comparison, validate
        import hashlib
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy required for paired bootstrap")
        mock=dict(config=dict(bus=0,case_set=PRIMARY,checks=CHECKS,graph_mode=GRAPH,n_warmup=1,
                  input_tokens=32768,output_tokens=128,chunk=8192,shards=[0],arm="bf16",
                  aiter_prefill=192,aiter_graph={"shape":48},
                  sampling=dict(temperature=0.,min_tokens=0,max_tokens=128,ignore_eos=True)),rows=[])
        for i in range(64):
            h = hashlib.sha256(str(i).encode()).hexdigest()
            mock["rows"].append(dict(shard=0,index=i,domain="hotpot" if i<32 else ("squad" if i<48 else "lookup"),
                request=h,response=h,replay=127,forced=0,calls=0,protected=0,checked=0,rescue=0,fields=1.,
                token_f1=1.,response_tokens=32,correct=1,prefill_s=1.,decode_s=1.,wall_s=2.))
        other=copy.deepcopy(mock)
        self.assertEqual(comparison({"bf16":mock,"replica":other},100)
                         ["pairs"]["replica_vs_bf16"]["speed"]["wall_s"]["ratio_ci95"],[1.,1.])
        other["config"]["bus"]=1
        with self.assertRaises(AssertionError):
            comparison({"bf16":mock,"replica":other},100)
        other["config"]["case_set"]=SEAL
        with self.assertRaises(AssertionError):
            validate(other)
        mock["rows"][-1]["forced"]=128
        with self.assertRaises(AssertionError):
            validate(mock)

    def test_midpoint_cannot_round_positive_127_to_128(self):
        # Every positive normal number is m*2^e with 1<=m<2.
        # Scale cancels. Check both endpoints for all high mantissas.
        import struct
        for bucket in range(128):
            lo, hi = 128 + bucket, 129 + bucket
            mid = (hi + lo) / 2
            self.assertLess(127 * hi / mid, 127.5)
            self.assertGreater(127 * lo / mid, 126.5)
            raw = (127 << 23) | (bucket << 16)
            val = struct.unpack("<f", struct.pack("<I", raw | 0x8000))[0]
            self.assertEqual(val, mid / 128)

    def test_rank8_order_preserves_all_finite_bf16_and_stable_ties(self):
        import struct
        previous = -2147483647
        # Ascending order includes -0, +0 (one tie), and excludes infinities/NaNs.
        for i in [*range(0xff7f, 0x8000, -1), *range(0x7f80)]:
            bits = struct.unpack("<i", struct.pack("<I", i << 16))[0]
            key = bits ^ ((bits >> 31) & 0x7fff0000)
            self.assertGreater(key, previous)
            self.assertGreater(key | 127, key)
            previous = key | 127
            self.assertEqual((previous ^ ((previous >> 31) & 0x7fff0000)) & -65536, bits)

    def test_cross_sites_uses_this_operator_board_and_proof(self):
        import receipt
        from cross_sites import NEW, OLD, own_proof

        base = json.loads((EVIDENCE / "b82-thresholds.json").read_bytes())
        dev = f"{(base['board'] + 1) % 256:02x}"
        pci = f"0000:{dev}:00.0"
        node = "/dev/dri/renderD128"
        names = (
            "grid.py",
            "front_error.py",
            "guard_cross.py",
            "repair_math.py",
            "sensitive.py",
            "runner.py",
        )
        probe = dict.fromkeys(names, "x" * 64)
        tested = dict(pci=pci, image=base["image"], scaffold=base["source"], source={})
        op = dict(
            cases=[(dt, n, 47, 256) for dt in ("fp16", "bf16") for n in (8192, 16384, 24576, 32768)],
            stage=base["stage"],
            binary=base["binary"],
            sha256="1" * 64,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            jobs = []
            for v in (OLD, NEW):
                folder = path / str(v)
                folder.mkdir()
                jobs.append(folder)
                launch = dict(
                    args=["--gpu", node],
                    source={},
                    probe=probe,
                    pinned=base["source"],
                    tested=dict(pci=pci, image=base["image"], proof=op),
                )
                (folder / "run.json").write_bytes(json.dumps(launch).encode())
                (folder / "guard-cross.json").write_bytes(json.dumps(dict(probe=probe, primary=v)).encode())
                (folder / "device.txt").write_text(pci + " " + node)
                (folder / "image.txt").write_text(base["image"])

            def digest(file):
                return {"pv_wave.so": base["binary"], "proof.json": op["sha256"], **probe}[file.name]

            with (
                patch.object(receipt, "origin", return_value=tested),
                patch.object(receipt, "op_check", return_value=op),
                patch.object(receipt, "sha", side_effect=digest),
            ):
                twins, identity = own_proof(path, jobs)
                self.assertEqual(identity, (int(dev, 16), "1" * 64))
                self.assertEqual([t["primary"] for t in twins], [OLD, NEW])
                (jobs[0] / "device.txt").write_text(f"0000:{base['board']:02x}:00.0 " + node)
                with self.assertRaises(AssertionError):
                    own_proof(path, jobs)

    def test_site_budget_overlaps_and_refuses_partial_results(self):
        import os

        from time_budget import collect, fingerprint

        with tempfile.TemporaryDirectory() as t:
            folders = []
            for i in range(2):
                base = Path(t) / str(i)
                base.mkdir()
                folders.append(base)
                run = base / "run.json"
                run.write_bytes(b"{}")
                os.utime(run, (1700000000 + i,) * 2)
                data = {
                    "arm": "pv",
                    "variant": 1119,
                    "complete": True,
                    "samples": [{"input_hash": "ab" * 32, "output_hash": "cd" * 32, "wall_s": 3.0}],
                }
                result = base / "requests.json"
                result.write_bytes(json.dumps(data).encode())
                os.utime(result, (1700000010 + i,) * 2)
            costs = collect(folders)
            self.assertEqual(costs["sum_ms"], 20000)
            self.assertEqual(costs["elapsed_ms"], 11000)
            self.assertNotIn(t, json.dumps(costs))
            self.assertEqual(costs["jobs"][0]["requests_s"], 3)
            self.assertEqual(costs["jobs"][0]["io"], fingerprint([("ab" * 32, "cd" * 32)]))
            with self.assertRaises(ValueError):
                collect(folders + folders)
            data["complete"] = False
            result.write_bytes(json.dumps(data).encode())
            with self.assertRaises(ValueError):
                collect(folders)
            with self.assertRaises(ValueError):
                fingerprint([("ab" * 32, "cd" * 32)] * 2)

    def test_separate_natural_trials_require_matching_controls_and_inputs(self):
        from score_contrast import align

        a, b = [json.loads((EVIDENCE / f"natural-{v}-pairs.json").read_bytes()) for v in (1119, 1099)]
        rows, policies = align(a, b)
        self.assertEqual(len(rows), 384)
        self.assertNotEqual(policies[0], policies[1])
        for row, x, y in zip(rows, a["rows"], b["rows"], strict=True):
            self.assertEqual(row["values"]["pv"], x["values"]["pv"])
            self.assertEqual(row["values"]["frozen"], y["values"]["pv"])
        for broken in ("input", "control", "score", "sampling"):
            trial = copy.deepcopy(b)
            if broken == "input":
                trial["rows"][33]["meta"]["input_hash"] = "0" * 64
            elif broken == "control":
                trial["rows"][282]["values"]["native"]["output_hash"] = "0" * 64
            elif broken == "score":
                q = trial["rows"][122]["values"]["bf16"]
                q["correct"] = not q["correct"]
            else:
                trial["receipts"][-1]["sampling"]["temperature"] = 0.1
            with self.subTest(broken=broken), self.assertRaises(AssertionError):
                align(a, trial)

    def test_output_contrast_never_exports_unmatched_timing(self):
        from score_contrast import analyze

        a, b = [json.loads((EVIDENCE / f"natural-{v}-pairs.json").read_bytes()) for v in (1119, 1099)]
        values = dict(identical_full_128=109, quality=dict(all={"won": 10}), speed={"wall_s": 99})
        with patch("score_contrast.stage.analyze", return_value={"paired": {"pv_vs_frozen": values}}):
            out = analyze(a, b)
        self.assertNotIn("speed", out)
        self.assertEqual(out["identical_full_128"], 109)
        self.assertEqual(out["quality"], values["quality"])

    def test_regression_positions_are_exactly_the_observed_1099_tail_risks(self):
        from pressure import POSITIONS, SITES

        witnesses = set()
        for i in range(6):
            page = json.loads((EVIDENCE / f"grid-1099-{i}.json").read_bytes())
            n, l, p = [page["fields"].index(k) for k in ("keys", "layer", "pv_only_l2")]
            for part in page["parts"]:
                for r in part["requests"]:
                    for m in r["measurements"]:
                        if m[p] >= 0.01:
                            witnesses.add((r["shard"], r["index"], m[n], m[l]))
        self.assertEqual(witnesses, set(SITES))
        self.assertEqual(len(POSITIONS), 12)
        self.assertTrue({(n, l) for _, _, n, l in SITES} <= set(POSITIONS))

    def test_regression_positions_constructed_inside_worker(self):
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        from pressure import POSITIONS

        mod = runpy.run_path(str(EVIDENCE.parent / "sensitive.py"))
        worker = SimpleNamespace(Audit=object, EXPECTED=POSITIONS, pipeline=None)
        fake = SimpleNamespace(inference_mode=lambda: lambda fn: fn)
        with patch.dict(sys.modules, torch=fake, pv_worker=worker):
            probe = mod["extension"]()()
            probe.install_sensitive = Mock(return_value=True)
            self.assertTrue(probe.install_pressure(1119))
            probe.install_sensitive.assert_called_once_with(True, 1119, set(POSITIONS))

    def test_regression_needs_verified_cases(self):
        import receipt
        from pressure import evidence

        origin = dict(source={k.name: sha(k) for k in EVIDENCE.parent.glob("*.py")}, pci="x", image="y")
        origin["source"]["pv_wave.hip"] = sha(EVIDENCE.parent / "pv_wave.hip")
        with (
            patch.object(receipt, "origin", return_value=origin),
            patch.object(receipt, "read", return_value=dict(args=dict(variants=[1119]))),
            patch.object(receipt, "op_check", return_value=dict(cases=[("bf16", 32768, 47, 256)])),
        ):
            with self.assertRaises(AssertionError):
                evidence(EVIDENCE, EVIDENCE.parent)

    def test_pv_terms_selection(self):
        from terms_check import plan

        # Every layer occurs once per prompt and total KV. Equal errors must
        # give stable, disjoint selections even if shards arrive out of order.
        data = {
            k: [
                dict(shard=i // 64, index=i % 64, layer=l, pv_only_l2=0.05)
                for i in range(383, -1, -1)
                for l in range(48)
            ]
            for k in (8192, 16384, 24576, 32768)
        }
        with patch("terms_check.select", side_effect=lambda x, keys: iter(x[keys])):
            a = plan(data)
            self.assertEqual(len(a), 20)
            self.assertEqual(a[5, 63, 32768, 47][0], "max")
            self.assertEqual(a[2, 63, 8192, 47][0], "median")
            self.assertEqual(a[5, 60, 8192, 7][0], "p99")
            data[16384].pop()
            with self.assertRaises(AssertionError):
                plan(data)

    def test_high_error_requests_ranked_within_task(self):
        from outcomes import split

        # Equal peaks stay deterministic independent of iteration order or grade.
        rows = [dict(shard=i // 4, index=i % 4, maximum=0.003 if i != 2 else 0.007) for i in range(8)]
        low, high = split(rows[::-1])
        self.assertEqual(high, [rows[7], rows[2]])
        self.assertEqual(len(low), 6)
        with self.assertRaises(AssertionError):
            split(rows[1:])

    def test_strict_flips_keep_field_scores_separate(self):
        from outcomes import describe

        a = dict(output_hash="a", correct=True, fields=1.0)
        b = dict(output_hash="b", correct=False, fields=0.75)
        c = dict(output_hash="c", correct=False)
        out = describe(
            [
                dict(maximum=0.009, values=dict(frozen=a, pv=b, native=b)),
                dict(maximum=0.003, values=dict(frozen=c, pv=c, native=c)),
            ]
        )
        self.assertEqual(out["vs"]["frozen"]["lost"], 1)
        self.assertEqual(out["vs"]["frozen"]["field_delta"], -2)
        self.assertEqual(out["vs"]["native"]["same_128"], 2)
        self.assertEqual(out["vs"]["native"]["field_count"], 8)

    def test_production_body_reuse(self):
        scope = json.loads((EVIDENCE / "scope74-isa.json").read_bytes())
        release = json.loads((EVIDENCE / "b74g-release.json").read_bytes())
        self.assertEqual(scope["protect"]["so"], release["binary"])
        bodies = {
            tag: {(op["bytes"], op["sha256"]) for op in bundle["functions"].values() if op["kind"] == 2}
            for tag, bundle in scope.items()
        }
        # Includes the old front guard as well as the two active 1017 bodies.
        self.assertEqual(len(bodies["protect"]), 3)
        self.assertEqual(bodies["protect"], bodies["layers"])
        for tag in ("pickup", "precise"):
            self.assertTrue(bodies["protect"].issubset(bodies[tag]))
        self.assertEqual(len({v["so"] for v in scope.values()}), 4)

    def test_kv_write_precedes_q_in_observer(self):
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        src = runpy.run_path(str(EVIDENCE.parent / "sensitive.py"))
        token = object()

        def tensor(heads):
            m = MagicMock(dtype=token, shape=(8192, heads, 128))
            m.contiguous.return_value.clone.return_value = m
            return m

        q, k, v = tensor(32), tensor(4), tensor(4)
        dummy = SimpleNamespace(bfloat16=token, inference_mode=lambda: lambda fn: fn)
        calls = []
        pipe = SimpleNamespace(shared=SimpleNamespace(write_paged_kv=lambda *xs: calls.append("kv")))
        expected = [(8192, 0), (8192, 1)]
        worker = SimpleNamespace(Audit=object, EXPECTED=expected, pipeline=pipe)
        op = SimpleNamespace(
            variant=1017,
            active=False,
            mixed=range(192),
            current=None,
            hits=[],
            meta={0: MagicMock()},
            buffer=[MagicMock()],
        )
        op.meta[0].__getitem__.return_value.tolist.return_value = [65536] * 4

        def attend():
            calls.append("output")
            op.hits.append(op.current)
            return q

        op.attend = attend
        op.forward = lambda *args: op.attend()
        with patch.dict(sys.modules, torch=dummy, pv_worker=worker):
            probe = src["extension"]()()
            probe._pv = op
            self.assertTrue(probe.install_sensitive())
            meta = SimpleNamespace(max_query_len=8192)
            op.current = (8192, 0)
            with self.assertRaises(AssertionError):
                op.forward(None, None, q, k, v, None, meta)
            op.current = None
            pipe.shared.write_paged_kv(k, v)
            with self.assertRaises(AssertionError):
                pipe.shared.write_paged_kv(k, v)
            op.current = (8192, 1)
            with self.assertRaises(AssertionError):
                op.forward(None, None, q, k, v, None, meta)
            op.current = (8192, 0)
            self.assertIs(op.forward(None, None, q, k, v, None, meta), q)
        self.assertEqual(calls, ["kv", "output"])
        self.assertEqual(probe._history[(8192, 0)], (k, v))
        self.assertIs(probe._checks[(8192, 0)][0], q)
        self.assertIsNone(probe._pending)

    def test_in_engine_sampling(self):
        from sensitive_check import MANDATORY, validate

        sample = dict(
            calls=192,
            graphs=127,
            forced=0,
            waves=0,
            heads=[0] * 4,
            measurements=[[n, l, 0, 0, 0, 0.0, 0.0, 0.0, 0.0] for n, l in sorted(MANDATORY)],
        )
        self.assertEqual(len(validate(sample)), 9)
        with self.assertRaises(AssertionError):
            validate(dict(sample, measurements=sample["measurements"][1:]))
        with self.assertRaises(AssertionError):
            validate(dict(sample, heads=[0, 0, 1, 0]))
        extra = [24576, 29, 1, 2, 1, 0.0001, 0.0002, 0.0003, 0.0004]
        extra_sample = dict(
            sample, waves=1, heads=[0, 0, 1, 0], measurements=[*sample["measurements"], extra]
        )
        self.assertEqual(len(validate(extra_sample)), 10)
        with self.assertRaises(AssertionError):
            validate(dict(extra_sample, forced=128))
        with self.assertRaises(AssertionError):
            validate(dict(extra_sample, measurements=[*extra_sample["measurements"], extra]))

    def test_integer_share_uses_visible_positions(self):
        from sensitive_check import MANDATORY, coverage, eligible

        sample = dict(
            calls=192,
            graphs=127,
            forced=0,
            waves=0,
            heads=[1, 0, 0, 0],
            tiles=12,
            cuts=[[8192, 0, [50]]],
            measurements=[
                [n, l, 0, 0, int(n == 8192 and l == 0), 0.0, 0.0, 0.0, 0.0] for n, l in sorted(MANDATORY)
            ],
        )
        got = coverage([sample])
        self.assertEqual(got["total"]["visible"], 48 * 32 * 32768 * 32769 // 2)
        self.assertEqual(eligible(8192) - eligible(8192, 50 * 128), sum(range(1, 13)) * 128 * 128)
        for n in (8192, 16384, 24576, 32768):
            # Independent token-by-token lower triangular count.
            expected = sum(
                max(0, (n - 8192) + (i // 128 + 1) * 128 - 512)
                for i in range(8192)
                if n > 8192 or i >= 2048
            )
            self.assertEqual(eligible(n), expected)
        with self.assertRaises(AssertionError):
            coverage([dict(sample, tiles=11)])
        with self.assertRaises(AssertionError):
            coverage([dict(sample, cuts=[])])

    def test_tables_keep_comparators_separate(self):
        from result_tables import deltas, perf, score

        panel = json.loads((EVIDENCE / "natural-928-summary.json").read_bytes())
        for function, count in ((perf, 4), (score, 4), (deltas, 3)):
            rows = function(panel).splitlines()
            self.assertEqual(len(rows), count + 2)
            self.assertEqual(len(set(row.count("|") for row in rows)), 1)
        self.assertIn("1.761", perf(panel))
        self.assertIn("201", score(panel).splitlines()[-1])

    def test_full_grid_report_rejects_bad_gates(self):
        from result_tables import all_positions

        m = dict(maximum=0.01, p99=0.004, exceed=1, prompts_exceeding=1, where=[0, 2, 44, 24576])
        block = dict(
            count=18432, same_l2=dict(m, exceed=0, maximum=0.001), pv_only_l2=m, algorithm_l2=m, actual_l2=m
        )
        chunks = (8192, 16384, 24576, 32768)
        summary = dict(
            prompts=384,
            output_matches=384,
            protection_matches=384,
            peer_only=False,
            forced_tokens=0,
            decode_graphs=384 * 127,
            tensors=73728,
            elements=73728 * 8192 * 32 * 128,
            repair_waves=0,
            metrics={"all": dict(block, count=73728), **{f"kv{k}": block for k in chunks}},
            visible_pv={str(k): dict(integer_share=0.84) for k in (*chunks, "total")},
        )
        parts = all_positions(summary, 1119)
        self.assertIn("84.00%", parts[2])
        self.assertIn("24K", parts[3])
        self.assertIn("1.0000%", parts[2])
        for k, bad in [
            ("prompts", 383),
            ("output_matches", 382),
            ("protection_matches", 10),
            ("forced_tokens", 1),
            ("peer_only", True),
        ]:
            with self.assertRaises(AssertionError):
                all_positions({**summary, k: bad}, 1119)

    def test_pinned_release_steps(self):
        from argparse import Namespace

        import reproduce as r

        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            source = base / "production"
            source.mkdir()
            args = Namespace(
                source=source,
                out=base / "out",
                gpu="/dev/dri/renderD777",
                captures=None,
                cases=base / "cases",
                steps=list(r.STAGES),
                plan=True,
            )
            items = dict(r.commands(args))
            for key, cmd in items.items():
                self.assertEqual(cmd[cmd.index("--family") + 1], "82")
                self.assertEqual(cmd[cmd.index("--variant") + 1], "1119")
                self.assertEqual(cmd[cmd.index("--gpu") + 1], args.gpu)
                self.assertEqual(Path(cmd[2]).parent, r.HERE if key in r.AUX else source.resolve() / r.REL)
                self.assertEqual("--op-source" in cmd, key == "confirmation")
                self.assertIn("--plan", cmd)
            self.assertFalse(args.out.exists())
            for name in r.RELEASES:
                args.release = name
                cfg = r.recipe(name)
                self.assertEqual(len(cfg["binary"]), 64)
                self.assertEqual(len(cfg["source"]), 40)
                for step, cmd in r.commands(args):
                    self.assertEqual(cmd[cmd.index("--family") + 1], str(cfg["family"]))
                    self.assertEqual(cmd[cmd.index("--variant") + 1], str(cfg["variant"]))
            with self.assertRaises(ValueError):
                r.recipe("../main")
            args.out = source / "inside"
            with self.assertRaises(ValueError):
                list(r.commands(args))
            args.out = base / "new"
            args.steps = ["fixed", "fixed"]
            with self.assertRaises(ValueError):
                list(r.commands(args))
            bad = args.out / "build"
            bad.mkdir(parents=True)
            original = r.recipe(r.DEFAULT)
            with self.assertRaisesRegex(ValueError, "family"):
                (bad / "run.json").write_text(
                    json.dumps(dict(binary=original["binary"], args=["-DPV_FAMILY=79"]))
                )
                r.confirm_build(args.out, original)
            (bad / "run.json").write_text(
                json.dumps(dict(binary=original["binary"], args=["-DPV_FAMILY=82"]))
            )
            (bad / "pv_wave.so").write_bytes(b"other build")
            with self.assertRaises(ValueError):
                r.confirm_build(args.out, original)

    def test_guard_events_are_paired_by_identity(self):
        from guard_cost import analyze

        pairs, events = (
            json.loads((EVIDENCE / f"natural-783-{part}.json").read_bytes()) for part in ("pairs", "guards")
        )
        a = analyze(pairs, events)
        self.assertEqual((a["affected"], a["repaired"]), (16, 0))
        self.assertEqual(a["key_groups"]["maximum"], 231)
        self.assertEqual(a["saved_prefill_wins"], 384)
        for field in ("binary", "sha256", "variant"):
            with self.assertRaises(AssertionError):
                analyze(pairs, dict(events, **{field: 0}))
        mutated = copy.deepcopy(events)
        mutated["events"][5][-2] += 1
        with self.assertRaises(AssertionError):
            analyze(pairs, mutated)
        with self.assertRaises(AssertionError):
            analyze(pairs, dict(events, events=events["events"][::-1]))

    def test_repetition_does_not_double_sample_size(self):
        from replication import compare

        a = json.loads((EVIDENCE / "natural-783-pairs.json").read_bytes())
        b = copy.deepcopy(a)
        with self.assertRaises(AssertionError):
            compare(a, b)
        for row in b["rows"]:
            row["meta"]["board"] += 1
        for arm in b["receipts"]:
            arm["board"] += 1
        report = compare(a, b)
        self.assertEqual(report["distinct_prompts"], 384)
        self.assertEqual(report["arms"]["pv"]["matching_128_tokens"], 384)
        b["rows"][1]["values"]["pv"]["correct"] = not b["rows"][1]["values"]["pv"]["correct"]
        with self.assertRaises(AssertionError):
            compare(a, b)
        b["rows"][1]["values"]["pv"]["output_hash"] = "0" * 64
        self.assertEqual(compare(a, b)["arms"]["pv"]["matching_128_tokens"], 383)
        b["rows"][0]["meta"]["domain"] = "changed"
        with self.assertRaises(AssertionError):
            compare(a, b)

    def test_inspector_matches_reconstructed_case_tuples(self):
        from inspect_run import match_receipts

        stored = json.loads((EVIDENCE / "natural-928b-receipt.json").read_bytes())
        new = copy.deepcopy(stored)
        new["proof"]["cases"] = list(map(tuple, new["proof"]["cases"]))
        match_receipts(stored, new)
        changed = copy.deepcopy(new)
        changed["proof"]["cases"].pop()
        with self.assertRaises(AssertionError):
            match_receipts(stored, changed)
        new["proof"]["binary"] = "0" * 64
        with self.assertRaises(AssertionError):
            match_receipts(stored, new)

    def test_sensitive_probe_uses_fixed_release(self):
        from unittest.mock import patch

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                "runner.py",
                "--gpu",
                "/dev/dri/renderD777",
                "--out",
                str(Path(tmp) / "out"),
                "--probe-source",
                str(runner.ROOT),
                "sensitive",
                "--shards",
                "0",
            ]
            with (
                patch.object(runner.sys, "argv", cmd),
                patch.object(runner, "SHELL_HASH", runner.sha(runner.REPLAY)),
            ):
                with self.assertRaisesRegex(ValueError, "separate checkout at f1bc51a"):
                    runner.launch()
            self.assertFalse((Path(tmp) / "out").exists())

    def test_real_tail_contract(self):
        import tail_span as span

        doc = json.loads((EVIDENCE / "b74g-tail.json").read_bytes())
        t = next(x for x in doc["tests"] if x["dtype"] == "fp16")
        row = span.samples(t, 1017, doc["args"]["rounds"])
        result = span.summary([dict(case="base", **row)])
        self.assertAlmostEqual(result["full"]["vs_vendor"], 2.31, places=2)
        self.assertGreater(result["ready"]["vs_vendor"], 2.36)
        t["time"]["median_us"]["vendor_full"] *= 2
        with self.assertRaises(AssertionError):
            span.samples(t, 1017, doc["args"]["rounds"])

    def test_inspector_uses_paired_means(self):
        from inspect_run import means

        pairs = json.loads((EVIDENCE / "natural-579-pairs.json").read_bytes())
        expected = json.loads((EVIDENCE / "natural-579-summary.json").read_bytes())
        observed = means(pairs)
        self.assertEqual(observed["n"], 384)
        for k, x in observed["ratio"].items():
            self.assertAlmostEqual(x, expected["paired"]["pv_vs_bf16"]["speed"][k]["ratio"], places=10)
        for arm, hits in observed["counts"].items():
            self.assertEqual(hits, expected["quality"][arm]["all"]["hits"])
        pairs["rows"][-1] = pairs["rows"][0]
        with self.assertRaises(AssertionError):
            means(pairs)

    def test_private_last_quarter(self):
        # The published dwords must agree with all four PV readers.
        # Check every address for both writer orders, including the holes.
        for private in (False, True):
            s = 4 if private else 3
            expected = {
                (s if g == 3 else g) * 256 + 64 * u + l: u * 256 + 64 * g + l
                for u in range(4)
                for g in range(4)
                for l in range(64)
            }
            self.assertEqual(sorted(expected.values()), list(range(1024)))
            self.assertEqual(max(expected) * 16 + 16, (s + 1) * 4096)
            for order in (False, True):
                actual = {}
                for t in range(256):
                    for i in range(4):
                        g, u = (t // 64, i) if order else (i, t // 64)
                        col = s if g == 3 else g
                        actual[col * 256 + u * 64 + t % 64] = u * 256 + g * 64 + t % 64
                self.assertEqual(actual, expected)
            if private:
                self.assertFalse(set(range(768, 1024)) & set(expected))
                self.assertFalse(set(range(1024, 1280)) & set(range(1024)))

    def test_activity_regression(self):
        from audit_bundle import check_pair

        data, trace, receipt = (
            json.loads((EVIDENCE / ("b65-" + k + ".json")).read_bytes())
            for k in ("model", "trace", "receipt")
        )
        check_pair(data, trace, receipt)
        trace["pv"]["chunk"][-1]["calls"]["pv_main"] = 47
        with self.assertRaises(AssertionError):
            check_pair(data, trace, receipt)

    def test_capture_space(self):
        with tempfile.TemporaryDirectory() as loc:
            with patch("runner.shutil.disk_usage") as q:
                q.return_value.free = 36 * (1 << 30)
                with self.assertRaises(OSError):
                    capture_space(Path(loc) / "all", 3)
                q.return_value.free = 37 * (1 << 30)
                self.assertGreater(capture_space(Path(loc) / "all", 3), 36 * (1 << 30))
                with self.assertRaises(ValueError):
                    capture_space(ROOT / "data", 1)
            (Path(loc) / "source.json").write_text("{}")
            with self.assertRaises(ValueError):
                check_cases(Path(loc), True, True)

    def test_live_custody(self):
        from capture_proof import PROBES

        paths = {
            name: EVIDENCE / ("b45-live-" + label + ".json")
            for name, label in (("base", "base"), ("squad96", "squad"), ("lookup277", "lookup"))
        }
        evidence = combine(paths)
        receipt = json.loads((EVIDENCE / "b45-capture.json").read_bytes())
        for name, item in receipt["probes"].items():
            self.assertEqual(item["live"]["binary"], evidence["binary"])
            self.assertEqual(item["op"], evidence["by_request"][name]["sha256"])
            self.assertEqual(item["live"]["input_hash"], PROBES[name])
            self.assertTrue(item["earliest_identical"])
            self.assertFalse(item["final_identical"])
        self.assertLess(evidence["all"]["metrics"]["pv_only_l2"]["maximum"], 0.01)

    def test_783_identity(self):
        documents = [
            json.loads((EVIDENCE / f"b53-{x}.json").read_bytes())
            for x in ["tail", "replay", "model", "trace", "events"]
        ]
        self.assertEqual(len({(a["binary"], a["stage"]) for a in documents}), 1)
        proof = json.loads((EVIDENCE / "b53-receipt.json").read_bytes())["proof"]
        self.assertEqual(proof["sha256"], sha(EVIDENCE / "b53-replay.json"))
        self.assertEqual(proof["binary"], documents[0]["binary"])
        self.assertEqual(documents[2]["hits"], {"16384": 48, "24576": 48, "32768": 48})
        self.assertTrue(all(n > 0 for n in documents[2]["paired_saving_ms"]["prefill_s"]))

    def test_handoff_lock(self):
        self.assertEqual(sha(REPLAY), SHELL_HASH)

    def test_risk(self):
        data = report(json.loads((EVIDENCE / "survey.json").read_bytes()))
        self.assertEqual(data["positions_per_head"], 64)
        self.assertEqual(
            [sum(bool(target(l, n)) for l in range(48)) for n in (16384, 24576, 32768)], [42, 47, 47]
        )
        for v in data["chunks"].values():
            w = v["window"]
            self.assertGreater(w["128-0"]["l2"], 0.02)
            self.assertLess(w["128-256"]["max"], 0.01)
            self.assertLess(w["128-T150"]["l2"], w["128-256"]["l2"])

    def test_policy(self):
        self.assertEqual([width(-1, l, 32768) for l in (0, 1, 34, 45, 47)], [0, 256, 256, 0, 256])
        self.assertEqual(width(-2, 34, 16384), 1024)
        self.assertEqual(width(0, 45, 16384), 0)
        for invalid in (-3, 64, 129, 2176):
            with self.assertRaises(ValueError):
                width(invalid, 47, 24576)

    def test_deployment_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser = cli()
            common = ["--out", tmp, "--gpu", "/dev/dri/renderD133"]
            with self.assertRaises(ValueError):
                plan(parser.parse_args(["complete", *common]))
            calls, paths = plan(parser.parse_args(["complete", *common, "--cases", tmp]))
            self.assertEqual(len(paths), len(set(paths)))
            device = [c for c in calls if "--gpu" in c]
            self.assertTrue(all(c[c.index("--gpu") + 1] == common[-1] for c in device))
            self.assertEqual(sum("--natural" in c for c in device), 3)
            self.assertEqual(sum("stage" in c for c in device), 1)
            self.assertEqual(sum("--no-timing" in c and "--layers" in c for c in device), 6)
            self.assertEqual(sum("--verified" in c for c in device), 3)
            self.assertTrue(all("--limit" not in c for c in device))

    def test_local_v_recoding_is_the_same_int8_fragment(self):
        # An alternate packer reduces over two pages and one column slab.
        # Match every dword of the existing 32-token packer independently.
        seen = set()
        for token in range(0,128,4):
            for channel in range(128):
                i, slab, j = token//4, channel//16, channel%16
                local = (i//8 * 1024 + slab//2 * 256 + (i%4)*64
                         + (slab%2)*2 + i%8//4 + j*4)
                strip = token%32//16
                lane = token%16//4*16 + j
                old = token//32 * 1024 + (slab//2 * 64 + lane)*4 + slab%2*2 + strip
                self.assertEqual(local, old)
                self.assertNotIn(local,seen)
                seen.add(local)
                self.assertEqual(i%16//4 * 512 + slab*64 + i%4*16 + j,
                                 token%64//16*512 + slab*64 + lane)
        self.assertEqual(seen,set(range(4096)))
        # Restore lookups use [channel-fragment, lane-group, register].
        by_channel = {c: c//16*16 + c%4*4 + c%16//4 for c in range(128)}
        for fragment in range(8):
            for group in range(4):
                for lane_item in range(4):
                    col = fragment * 16 + group + lane_item*4
                    self.assertEqual(by_channel[col],fragment*16+group*4+lane_item)

    def test_matched_v_wave_permutation(self):
        # d enumerates whole 64-lane vectors. Each lane reads two
        # adjacent 16-column operands, for eight or four fragments.
        for fragments in (4, 8):
            order = []
            for i in range(fragments):
                for wave in range(4):
                    d = 4 * i + wave
                    order.append((d % fragments) * 4 + d // fragments)
            self.assertEqual(sorted(order), list(range(4 * fragments)))
            panels = []
            for offset in (0, 2):
                for d in range(fragments * 2):
                    panels.append((d % fragments) * 4 + d // fragments + offset)
            self.assertEqual(panels, order)
            for col in range(4):
                for u in range(fragments):
                    self.assertEqual(order[col * fragments + u], u * 4 + col)

    def test_candidate_does_not_change_physical_cache_contract(self):
        import ast

        # Run only the pure geometry/feature selectors on the CPU.
        tree = ast.parse((EVIDENCE.parent / "pv_stage.py").read_text(encoding="utf-8"))
        names = (
            "policy",
            "refit",
            "exp_mode",
            "edge_width",
            "token_rescue",
            "aligned_v",
            "stats_spec",
            "v_guard",
            "centered_fit",
            "k_correction",
            "shift_limits",
            "p_levels",
        )
        tree.body = [
            n
            for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.FunctionDef) and n.name in ("range_factor", "isolated", "fp_control"))
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("FRONT", "TRANSFER"))
        ]
        from risk import BOUNDED, CODE_MASS, NEXT

        env = dict(FRONT=FRONT, CLIP_BUDGET=CLIP_BUDGET, NEXT=NEXT, BOUNDED=BOUNDED)
        exec(compile(tree, "<feature selectors>", "exec"), env)
        for variant in CODE_MASS:
            control = 1209 if variant in BOUNDED else 1153
            for feature in names:
                self.assertEqual(env[feature](variant), env[feature](control))
        for variant in (*range(1230,1259),*range(1260,1265),*range(1266,1270)):
            self.assertEqual(env["fp_control"](variant),variant in (1230,1232))
            self.assertEqual(env["exp_mode"](variant),6)
            for feature in names:
                self.assertEqual(env[feature](variant),env[feature](1209))
            for n in (8192,16384,24576,32768):
                for feature in ("range_factor","shift_limits"):
                    self.assertEqual(env[feature](variant,n),env[feature](1209,n))
        for variant in (1126, 1127, 1128, 1129, 1134, 1135, 1136, 1137, 1138, 1139, 1140, 1141, 1142, 1175, 1176, 1177, 1178, 1179, 1180):
            self.assertEqual(env["fp_control"](variant), variant in (1126, 1128, 1135, 1136, 1137, 1139, 1140, 1175, 1178))
            for feature in names:
                control = 1125 if variant in (1128, 1129, 1137, 1138, 1140, 1142, 1178, 1179, 1180) else 1119
                self.assertEqual(env[feature](variant), env[feature](control))
            for n in (8192, 16384, 24576, 32768):
                self.assertEqual(env["range_factor"](variant, n), env["range_factor"](1119, n))
                self.assertEqual(env["shift_limits"](variant, n), (-1, 4096))
        current = tuple(env[n](928) for n in names)
        self.assertEqual(current, ((4, 2, 128), True, 2, 128, True, True, 3, True, 2, 1, (64, 381.0), 127))
        for variant in (930, 932, 933, 934, 935, *range(950, 996), *range(1002, 1073)):
            self.assertEqual(current, tuple(env[n](variant) for n in names))
        self.assertEqual(env["shift_limits"](1003, 8192), (16, 254.0))
        self.assertEqual(env["shift_limits"](1009, 8192), (1, 127.5))
        self.assertEqual(env["shift_limits"](1009, 16384), (64, 381.0))
        self.assertEqual(env["shift_limits"](1017, 16384), (64, 381.0))
        self.assertEqual(env["shift_limits"](1015, 8192), (16, 254.0))
        self.assertEqual(env["shift_limits"](1017, 8192), (4, 190.5))
        for v in range(1010, 1018):
            self.assertEqual(env["range_factor"](v, 8192), (1.25, 1.5, 2.0, 1.25)[(v - 1010) % 4])
            for n in (16384, 24576, 32768):
                self.assertEqual(env["range_factor"](v, n), 1.0)
        for v in range(1073, 1091):
            w = 4 if v in (1073, 1082, 1083, 1084) else 8
            self.assertEqual(((w, 2, 128), *current[1:]), tuple(env[n](v) for n in names))
        for v in range(1063, 1073):
            self.assertEqual(env["isolated"](v, 8192), v not in (1069, 1070))
            self.assertFalse(env["isolated"](v, 16384))
            self.assertEqual(
                env["shift_limits"](v, 8192), (4, 190.5) if v in (1063, 1067, 1070) else (1, 127.5)
            )
        for v in range(1111, 1125):
            self.assertEqual(FRONT[v], 2048)
            for n in (8192, 16384, 24576, 32768):
                self.assertEqual(env["range_factor"](v, n), env["range_factor"](1099, n))
                if v in CLIP_BUDGET:
                    self.assertEqual(env["shift_limits"](v, n), (-1, CLIP_BUDGET[v][int(n > 8192)]))
            for feature in set(names) - {"shift_limits"}:
                self.assertEqual(env[feature](v), env[feature](1099))
        self.assertEqual(env["shift_limits"](1111, 32768), (4, 190.5))
        self.assertEqual(env["shift_limits"](1122, 8192), (4, 174.625))
        self.assertEqual(env["shift_limits"](1122, 32768), (8, 174.625))
        # Family 83 pairs late and early chunks and preserves the PV contract.
        self.assertEqual(FRONT[1125], FRONT[1119])
        self.assertEqual(CLIP_BUDGET[1125], CLIP_BUDGET[1119])
        self.assertEqual((env["exp_mode"](1119), env["exp_mode"](1125)), (2, 0))
        for n in (8192, 16384, 24576, 32768):
            for f in ("shift_limits", "range_factor", "isolated"):
                self.assertEqual(env[f](1119, n), env[f](1125, n))
        for f in set(names) - {"exp_mode"}:
            self.assertEqual(env[f](1119), env[f](1125))
        self.assertFalse(env["aligned_v"](929))
        self.assertEqual(env["exp_mode"](931), 0)
        for v in range(1091, 1111):
            self.assertEqual(FRONT[v], 2048)
            for n in (8192, 16384, 24576, 32768):
                for feature in ("range_factor", "shift_limits", "isolated"):
                    self.assertEqual(env[feature](v, n), env[feature](1017, n))
            for feature in names:
                if feature == "exp_mode" and v in (1091, 1093):
                    self.assertEqual(env[feature](v), 0)
                else:
                    self.assertEqual(env[feature](v), env[feature](1017))

    def test_head_stripes(self):
        expected = {(h, x) for x in range(512) for h in range(4)}
        for i in range(19):
            halves = 2 if i >= 10 else 1
            width = 1 << (i % 10)
            mapped = [
                (y & 3, j if y & 4 else 511 - j)
                for z in range(512 // (halves * width))
                for y in range(halves * 4)
                for x in range(width)
                for j in [z * width + x]
            ]
            self.assertEqual(len(mapped), 2048)
            self.assertEqual(set(mapped), expected)
            self.assertEqual(FRONT[1044 + i], 2048)

    def test_find_a_tensor_including_zero_indices(self):
        import locate

        d = dict(
            fields=list(locate.ITEMS),
            parts=[
                dict(
                    requests=[
                        dict(
                            shard=0,
                            index=i,
                            domain=t,
                            measurements=[
                                [8192, 0, 0, 0, 0, 0.001, pv, pv, 0.004],
                                [32768, 23, 0, 0, 1, 0.002, 0.001, 0.002, 0.003],
                            ],
                        )
                        for i, (t, pv) in enumerate([("squad", 0.009), ("lookup", 0.01), ("hotpot", 0.01)])
                    ]
                )
            ],
        )
        items = list(locate.select(d, layer=0))
        sel = locate.by_position(items)[0, 8192]["pv_only_l2"]
        self.assertEqual(sel["exceed"], 2)
        v = locate.rank(items, "pv_only_l2")[0]
        self.assertEqual(sel["where"], [v["shard"], v["index"], v["layer"], v["keys"]])
        self.assertEqual(v["index"], 2)
        z = list(locate.select(d, keys=32768, task="squad"))
        self.assertEqual(len(z), 1)
        self.assertEqual((z[0]["index"], z[0]["shifts"]), (0, 1))
        with self.assertRaises(ValueError):
            locate.rank(items, "unknown")

    def test_archived_bus_ids_survive_json_serialization(self):
        from unittest.mock import patch

        import locate

        expected = {"boards": {133: 64, 245: 320}, "prompts": 384}
        raw = json.loads(json.dumps(expected))
        with (
            patch.object(locate, "read", return_value=raw),
            patch.object(locate.grid_check, "load_many", return_value={"parts": []}),
            patch.object(locate.grid_check, "analyze", return_value=expected),
        ):
            self.assertEqual(locate.archived(), {"parts": []})
            raw["boards"]["133"] = 63
            with self.assertRaises(AssertionError):
                locate.archived()

    def test_offline_docker_mounts_only_snapshot(self):
        from unittest.mock import patch

        import offline

        image = "sha256:" + "a" * 64
        with (
            patch.object(offline.os, "getuid", return_value=111, create=True),
            patch.object(offline.os, "getgid", return_value=999, create=True),
        ):
            with self.assertRaises(ValueError):
                offline.command(Path.cwd(), "image:latest", [], False)
            with self.subTest(image="pinned"):
                from pathlib import PurePosixPath

                root = PurePosixPath("/tmp/private")
                a = offline.command(root, image, ["original"], False)
                self.assertEqual(a[-3:], ["review.py", "--subset", "original"])
                self.assertEqual(a[a.index("--user") + 1], "111:999")
                for cmd in (a, offline.command(root, image, [], True)):
                    self.assertEqual(cmd.count("-v"), 1)
                    self.assertIn("/tmp/private:/archive:ro", cmd)
                    self.assertIn("--read-only", cmd)
                    self.assertEqual(cmd[cmd.index("--network") + 1], "none")
                    self.assertEqual(cmd[cmd.index("--pull") + 1], "never")
                    self.assertNotIn("--device", cmd)
                    self.assertNotIn("--privileged", cmd)

    def test_owner_default_matches_measured_dispatch(self):
        import reproduce as r

        with tempfile.TemporaryDirectory() as tmp:
            args = cli().parse_args(["develop", "--out", tmp, "--gpu", "/dev/dri/renderD130"])
            cfg = r.recipe(r.DEFAULT)
            self.assertEqual((args.family, args.variant), (cfg["family"], cfg["variant"]))
            jobs, _ = plan(args)
            build = next(c for c in jobs if "compile" in c)
            self.assertIn("-DPV_FAMILY=82", build)
            replay = next(c for c in jobs if "--first-inputs" in c)
            self.assertEqual(replay[replay.index("--variants") + 1], "1119")
            model = next(c for c in jobs if "model" in c)
            self.assertEqual(model[model.index("--variant") + 1], "1119")
            self.assertEqual(
                model[model.index("--keys") + 1 : model.index("--keys") + 5],
                ["8192", "16384", "24576", "32768"],
            )
            self.assertIn("--first-pair", model)
            self.assertIn("--verified", model)
            self.assertIn(str(Path(tmp).resolve() / "replay"), model)

    def test_first_requires_visible_history(self):
        self.assertEqual(first_layers(934), set(range(48)))
        with self.assertRaises(ValueError):
            first_layers(928)
        with tempfile.TemporaryDirectory() as tmp:
            args = ["complete", "--out", tmp, "--gpu", "/dev/dri/renderD131", "--cases", tmp]
            jobs, _ = plan(cli().parse_args(args + ["--variant", "934", "--family", "66"]))
            matches = lambda s: [row for row in jobs if s in row]
            self.assertEqual(len(matches("--first-inputs")), 4)
            self.assertEqual(len(matches("--first-pair")), 1)
            self.assertEqual(len(matches("--front")), 2)
            self.assertEqual(len(matches("--keys")), 9)
            self.assertTrue(all(t[t.index("--keys") + 1] == "8192" for t in matches("--keys")))
            self.assertEqual(len([row for row in matches("capturepv") if "--all-chunks" in row]), 1)

    def test_pinned_confirmation_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "producer"
            src = base / "research/bw1000_pv/runner.py"
            src.parent.mkdir(parents=True)
            src.touch()
            args = ["--out", tmp, "--gpu", "/dev/dri/renderD131", "--cases", tmp, "--op-source", str(base)]
            commands, _ = plan(cli().parse_args(["confirmation-capture", "confirmation", *args]))
            self.assertEqual(sum(str(src.resolve()) in c for c in commands), 6)
            self.assertNotIn(str(src.resolve()), commands[0])
            with self.assertRaises(ValueError):
                plan(cli().parse_args(["tail", *args]))

    def test_independent_confirmation(self):
        import reserve

        self.assertFalse(set(reserve.NAMES + ("squad96", "lookup277")) & set(reserve.CONFIRM_NAMES))
        self.assertEqual(len(reserve.CONFIRM_NAMES), 6)
        with tempfile.TemporaryDirectory() as tmp:
            phases = [
                "confirmation-capture",
                "confirmation",
                "--out",
                tmp,
                "--gpu",
                "/dev/dri/renderD131",
                "--cases",
                tmp,
                "--variant",
                "1017",
                "--family",
                "74",
            ]
            cmds, paths = plan(cli().parse_args(phases))
            self.assertEqual(len(paths), len(set(paths)))
            self.assertEqual(sum("--confirmation" in row for row in cmds), 2)
            self.assertEqual(sum("--all-first-layers" in row for row in cmds), 6)
            self.assertEqual(sum("--all-chunks" in row for row in cmds), 2)
            self.assertEqual(
                {Path(row[row.index("--inputs") + 1]).name for row in cmds if "op" in row},
                set(reserve.CONFIRM_NAMES),
            )

    def test_additional_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps = ["reserve", "challenge", "--out", tmp, "--gpu", "/dev/dri/renderD130"]
            with self.assertRaises(ValueError):
                plan(cli().parse_args(steps))
            cmds, _ = plan(cli().parse_args(steps + ["--cases", tmp, "--variant", "928", "--family", "65"]))
            self.assertEqual(sum("--reserve" in c for c in cmds), 1)
            self.assertEqual(sum("--no-timing" in c for c in cmds), 6)
            self.assertFalse(any("--all-first-layers" in c for c in cmds))
            more, _ = plan(cli().parse_args(steps + ["--cases", tmp, "--variant", "934", "--family", "66"]))
            self.assertEqual(sum("--all-first-layers" in c for c in more), 6)
            self.assertEqual(sum("--all-chunks" in c for c in more), 2)
            self.assertTrue(all("--natural" not in c for c in cmds))

    def test_causal_guard(self):
        raw = json.loads((EVIDENCE / "b57-causal.json").read_bytes())
        self.assertTrue(raw["complete"])
        groups = raw["tests"]
        assert len(groups) == 4
        for g in groups:
            checks = g["checks"]
            self.assertEqual(len(checks), 6)
            if g["token_mask"]:
                self.assertTrue(all(x["prior_tokens_changed"] == x["nonfinite"] == 0 for x in checks))
            else:
                self.assertGreater(max(x["nonfinite_in_prefix"] for x in checks), 0)
        with tempfile.TemporaryDirectory() as tmp:
            tasks = ["smoke", "--out", tmp, "--gpu", "/dev/dri/renderD131"]
            launches, _ = plan(cli().parse_args(tasks))
            self.assertEqual(sum("causal" in c for c in launches), 1)
            with self.assertRaises(ValueError):
                plan(cli().parse_args(tasks + ["--variant", "783"]))

    def test_hardware_counters(self):
        data = json.loads((EVIDENCE / "b45-counters.json").read_bytes())
        result = summarize(data)
        self.assertEqual(result["metrics"][672]["SQ_LDS_BANK_CONFLICT"]["median"], 0)
        for tamper in ["verified", "KernelName"]:
            d = copy.deepcopy(data)
            lds = d["passes"]["lds"]
            if tamper == "verified":
                lds["verified"] = False
            else:
                lds["rows"][-2][tamper] = "wrong"
            with self.assertRaises(AssertionError):
                summarize(d)

    def test_layer_balance_and_partial_dispatch(self):
        from layer_study import ORDER, PROTECTED, check_sample

        self.assertEqual(len(set(ORDER)), 6)
        for slot in range(3):
            for name in PROTECTED:
                self.assertEqual(sum(o[slot] == name for o in ORDER), 2)
        good = json.loads((EVIDENCE / "b74g-first-pair.json").read_bytes())["samples"][1]
        assert good["pv"]["calls"] == 192 and good["round"] == 0
        good.update(arm="full", token_query=0, fragment=0, forced=128)
        check_sample(good, 0, "full")
        good.update(arm="keep0", token_query=3, fragment=1)
        with self.assertRaises(AssertionError):
            check_sample(good, 0, "keep0")
        good["pv"].update(
            calls=188,
            fit_calls=188,
            fit_layers=47,
            checked_heads=752,
            by_keys={str(8192 * k): 47 for k in range(1, 5)},
        )
        check_sample(good, 0, "keep0")

    def test_rescue_evidence_matches_flagged_tensor(self):
        from audit_bundle import checked_repairs

        d = json.loads((EVIDENCE / "b74p-rescue.json").read_bytes())
        e = json.loads((EVIDENCE / "b74p-replay-base.json").read_bytes())
        identity = (1014, e["binary"], e["stage"])
        x = checked_repairs(d, identity, e["tests"][2])
        self.assertEqual(x["repaired_l2"], 0)
        with self.assertRaises(AssertionError):
            checked_repairs(d, identity, e["tests"][1])
        d["tests"][0]["rows"][0]["effective_l2"] = 0.01
        with self.assertRaises(AssertionError):
            checked_repairs(d, identity, e["tests"][2])

    def test_schedule_switch_rejects_missing_or_reordered_arms(self):
        from schedule_audit import TIMES, TRAJECTORY, analyze

        s = dict(
            ids=[1017, 1094],
            complete=True,
            graph_mode="FULL_DECODE_ONLY",
            chunk=8192,
            n_in=32768,
            n_out=128,
            forced_trajectory=TRAJECTORY,
            proof="1" * 64,
            binary="2" * 64,
            stage="3" * 64,
            rounds=8,
            samples=[],
        )
        s["policies"] = {str(v): f"P127-{v}-8192-16384-24576-32768-tail256" for v in s["ids"]}
        for i in range(s["rounds"]):
            for v in s["ids"] if i % 2 == 0 else s["ids"][::-1]:
                vals = dict(zip(TIMES, [2.3, 1.1, 3.4 if v == 1017 else 3.39]))
                meta = dict(
                    variant=v, calls=192, fit_layers=48, by_keys={str(8192 * j): 48 for j in range(1, 5)}
                )
                s["samples"].append(dict(round=i, variant=v, pv=meta, graph_replays=127, **vals))
        r = analyze(s)
        self.assertAlmostEqual(r["wall_s"]["saved_ms"], 10)
        self.assertEqual(r["prefill_s"]["wins"], 0)
        for field, value in (("round", 1), ("variant", 1094), ("graph_replays", 126)):
            changed = copy.deepcopy(s)
            changed["samples"][0][field] = value
            with self.assertRaises(AssertionError):
                analyze(changed)
        s["samples"][0]["pv"]["by_keys"]["8192"] = 47
        with self.assertRaises(AssertionError):
            analyze(s)

    def test_same_symbol_needs_an_independent_device_label(self):
        striped = json.loads((EVIDENCE / "b76-counters.json").read_bytes())
        for allow in (False, True):
            with self.assertRaisesRegex(AssertionError, "compiler aliases"):
                summarize(striped, split_by_lds=allow)
        # Exercise the strict cross-pass check independently of the profiler.
        data = json.loads((EVIDENCE / "b75-counters.json").read_bytes())
        good = summarize(data, split_by_lds=True)
        self.assertEqual(good["lds_bytes"][1019], 16384)
        self.assertEqual(good["lds_bytes"][1020], 20480)
        data["passes"]["lds"]["rows"][2]["lds"] = "20480"
        with self.assertRaises(AssertionError):
            summarize(data, split_by_lds=True)

    def test_full_replay(self):
        paths = {
            name: EVIDENCE / ("b41-replay-" + suffix + ".json")
            for name, suffix in (("base", "base"), ("squad96", "squad"), ("lookup277", "lookup"))
        }
        result = combine(paths)
        self.assertEqual(result["all"]["elements"], 432 * 33554432)
        self.assertLess(result["all"]["metrics"]["pv_only_l2"]["maximum"], 0.01)
        with self.assertRaises(AssertionError):
            combine(dict(paths, lookup277=paths["base"]))

    def test_matrix_layout(self):
        for which in ("K", "V"):
            pos = []
            for h in range(4):
                for slot in range(64):
                    for d in range(128):
                        if which == "K":
                            x = (
                                (slot // 16 * 16 + d // 8) * 128
                                + (slot % 4 * 4 + slot % 16 // 4) * 8
                                + d % 8
                            )
                        else:
                            x = (
                                (slot // 16 * 8 + d // 16) * 256
                                + (slot % 16 // 4 * 16 + d % 16) * 4
                                + slot % 4
                            )
                        pos.append(h * 8192 + x)
            self.assertEqual(sorted(pos), list(range(32768)))

    def test_balanced_three_way_comparison(self):
        from collections import Counter

        import triad

        cases = [
            (s, i, "hotpot" if i < 32 else "lookup" if i < 48 else "squad")
            for s in range(6)
            for i in range(64)
        ]
        orders = triad.assigned(cases)
        self.assertEqual(orders, triad.assigned(cases[::-1]))
        self.assertEqual(Counter(orders.values()), dict.fromkeys(triad.ORDERS, 64))
        self.assertEqual(triad.strategies(1099), triad.ARMS)
        from itertools import permutations

        hardware = triad.strategies(1125)
        self.assertEqual(hardware, ("frozen", "1119", "1125"))
        other = triad.assigned(cases, hardware)
        self.assertEqual(Counter(other.values()), dict.fromkeys(permutations(hardware), 64))
        for v in (1117, 1118, 1122, 1124):
            panel = triad.strategies(v)
            self.assertEqual(panel, ("frozen", "1099", str(v)))
            other = triad.assigned(cases, panel)
            mapping = dict(zip(triad.ARMS, panel))
            self.assertEqual(other, {key: tuple(mapping[k] for k in x) for key, x in orders.items()})
        with self.assertRaises(AssertionError):
            triad.strategies(1017)
        for d, n in triad.DOMAINS.items():
            sub = Counter(orders[s, i] for s, i, t in cases if t == d)
            self.assertEqual(sub, dict.fromkeys(triad.ORDERS, n // 6))
        with self.assertRaises(AssertionError):
            triad.assigned(cases[:-1])
        with self.assertRaises(AssertionError):
            triad.assigned(cases[:-1] + cases[-2:-1])

    def test_grid_requires_every_layer_and_the_same_prompt(self):
        import grid_check as gc

        case = gc.read(gc.ROOT / "natural-1017-pairs.json")["rows"][0]["meta"]
        pin = gc.read(gc.ROOT / "b80h-release.json")
        r = dict(
            shard=case["shard"],
            index=case["index"],
            domain=case["domain"],
            calls=192,
            graphs=127,
            forced=0,
            waves=0,
            input_hash=case["input_hash"],
            output_hash="different",
            heads=[0] * 4,
            tiles=0,
            cuts=[],
            measurements=[
                [n, l, 0, 0, 0, 0.00001, 0.002, 0.003, 0.004]
                for n in (8192, 16384, 24576, 32768)
                for l in range(48)
            ],
        )
        part = dict(
            binary=pin["binary"],
            source=pin["source"],
            stage="stage",
            board=1,
            image=gc.read(gc.ROOT / "b74g-receipt.json")["image"],
            case_set=case["cases"],
            probe=dict.fromkeys(["runner.py", "grid.py", "repair_math.py", "sensitive.py"], "test"),
            limit=0,
            shards=[case["shard"]],
            start=case["index"],
            end=case["index"] + 1,
            finished=True,
            requests=[r],
        )
        data = dict(parts=[part], fields=list(gc.ITEMS))

        def check():
            return gc.analyze(data, partial=True, peer_only=True)

        z = check()
        self.assertEqual(z["elements"], 192 * 33554432)
        self.assertEqual(z["output_matches"], 0)
        self.assertEqual(z["metrics"]["all"]["same_l2"]["exceed"], 0)
        # An identically shaped live grid from another source cannot stand
        # in for a modified clamp threshold, even in a partial audit.
        design = gc.read(gc.ROOT / "b81-design.json")
        newer = copy.deepcopy(data)
        x = newer["parts"][0]
        x.update(source=design["source"], binary=design["binary"], variant=1111)
        self.assertEqual(gc.analyze(newer, True, True, variant=1111)["tensors"], 192)
        for alt in [1099, 1112]:
            with self.assertRaises(AssertionError):
                gc.analyze(newer, True, True, variant=alt)
        with self.assertRaises(AssertionError):
            gc.analyze(data, True, True, variant=1111)
        r["measurements"][-1][5] = 0.01
        self.assertEqual(check()["metrics"]["all"]["same_l2"]["exceed"], 1)
        r["input_hash"] = "unknown"
        with self.assertRaises(AssertionError):
            check()
        r["input_hash"] = case["input_hash"]
        r["measurements"].pop()
        with self.assertRaises(AssertionError):
            check()

    def test_dual_rejects_missing_and_mismatching_tensors(self):
        import dual_check as dc

        chunks = [
            dict(keys=n, layers=48, elements=48 * dc.CELLS, totals=[0] * 5, details=[]) for n in dc.KEYS
        ]
        row = dict(
            chunks=chunks,
            graph_replays=127,
            forced=0,
            checked=192,
            shifts={},
            waves=0,
            shard=0,
            index=0,
            input_hash="abc",
            output_hash="def",
            domain="lookup",
            tiles=0,
        )
        self.assertEqual(dc.sample(row)["hits"], 192)
        with self.assertRaises(AssertionError):
            dc.sample(dict(row, chunks=chunks[1:]))
        chunks[1].update(totals=[0, 0, 0, 0, 1], details=[[21, 0, 0, 0, 0, 1]])
        with self.assertRaises(AssertionError):
            dc.sample(row)
        row["waves"] = 1
        self.assertEqual(dc.sample(row)["guards"][-1], 1)
        for index in range(4):
            t = [0, 0, 0, 0, 1]
            t[index] += 1
            chunks[1].update(totals=t, details=[[21, *t]])
            with self.assertRaises(AssertionError):
                dc.sample(row)
        chunks[1].update(totals=[0] * 5, details=[[21, 1, 0, 0, 0, 0]])
        with self.assertRaises(AssertionError):
            dc.sample(dict(row, waves=0))

    def test_counterfactual_controls(self):
        from guard_cross import ARMS, SITES
        from guard_review import CHECKS

        self.assertEqual(ARMS, (1099, 1119))
        keys = {(*r, *pos) for r, slots in SITES.items() for pos in slots}
        self.assertEqual(keys, CHECKS | {(2, 24, 8192, 25)})
        tag = json.loads((EVIDENCE / "b82h-release.json").read_bytes())
        screen = json.loads((EVIDENCE / "b82-screen.json").read_bytes())
        self.assertEqual(tag["binary"], screen["binary"])
        self.assertTrue(screen["verified"] and set(ARMS) <= set(screen["args"]["variants"]))
        self.assertTrue(all(t["accuracy"][str(v)]["same_l2"] < 0.01 for t in screen["tests"] for v in ARMS))

    def test_same_board_replay_required(self):
        from grid_proof import match

        identity = dict(board=19, image="one", source="two", binary="three", stage="four", variant=1099)
        callers = {"proof": identity}
        trial = dict(identity, op="proof", requests=[1] * 384)
        del trial["variant"]  # first 1099 packs predate the variant field
        self.assertEqual(match([trial], callers), {"proof": 384})
        for key in [*identity, "op", "requests"]:
            bad = dict(trial)
            bad[key] = [] if key == "requests" else "unrelated"
            with self.assertRaises(AssertionError):
                match([bad], callers)
        with self.assertRaises(AssertionError):
            match([trial], {**callers, "other": identity})

    def test_fixed_input_extremes(self):
        from cross_sites import select, split
        from guard_cross import SITES, selected_sites

        self.assertEqual(SITES, selected_sites(None))
        for invalid in ([], ["0:1:8192:48"], ["6:4:8192:3"], ["2:3:8000:0"], ["0:2:8192:1"] * 2):
            with self.assertRaises(ValueError):
                selected_sites(invalid)
        rows = [
            ((1, 5, 24576, 3), 0.0100, 0.006, 0),
            ((1, 5, 24576, 1), 0.002, 0.004, 0),
            ((0, 2, 24576, 2), 0.007, 0.008, 0),
            ((0, 6, 24576, 2), 0.004, 0.012, 1),
        ]

        def val(t, w):
            return dict(pv_only_l2=t, waves=w)

        cases, repairs = select([(p, val(a, 0), val(b, w)) for p, a, b, w in rows])
        self.assertEqual(cases["1:5:24576:3"], ["at_least_one_pct", "decrease"])
        self.assertEqual(cases["1:5:24576:1"], ["increase"])
        self.assertEqual(cases["0:2:24576:2"], ["new_max"])
        self.assertEqual(repairs, ["0:6:24576:2"])
        self.assertEqual(selected_sites(list(cases))[1, 5], [(24576, 1), (24576, 3)])
        x = split(0.013, 0.004, 0.008, 0.003)
        self.assertAlmostEqual(x["mean_local"], 0.007)
        self.assertAlmostEqual(x["mean_input_change"], 0.003)
        self.assertAlmostEqual(x["interaction"], 0.004)
        self.assertAlmostEqual(split(0.003, 0.003, 0.004, 0.004)["mean_local"], 0)

    def test_guard_compare_threshold(self):
        import grid_compare as g

        def result(x, shifted):
            return {"pv_only_l2": x, "shifts": shifted}

        pair = [
            (result(0.01, 0), result(0.004, 1)),
            (result(0.003, 1), result(0.01, 2)),
            (result(0.0, 0), result(0.0, 0)),
        ]
        z = g.describe(pair)
        self.assertEqual(
            [z[k] for k in ("count", "above_to_below", "below_to_above", "equal", "shifts")],
            [3, 1, 1, 1, [1, 3]],
        )
        self.assertEqual(z["new"]["median"], 0.004)
        with self.assertRaises(AssertionError):
            g.quantiles([0.0, float("inf")])
        with self.assertRaises(AssertionError):
            g.quantiles([float("nan"), 0.5])

    def test_extra_recall_is_not_stage_data(self):
        from extra_recall import BASE, DATA
        from stage import verify_recall

        row = {
            "audit": {
                "graph_replays": 127,
                "frozen_output_steps": 0,
                "scheduled_items": [8192] * 4 + [1] * 127,
            }
        }
        samples = [
            dict(
                row,
                input_hash=f"{i:064x}",
                output_hash=f"{i + 3:064x}",
                shard=-1,
                index=i,
                score=dict(correct=True, fields=1.0, response_tokens=34),
                domain="lookup",
                wall_s=6.0,
                prefill_s=4.0,
                decode_s=1.9,
            )
            for i in range(240)
        ]
        run = dict(
            complete=True,
            case_set=DATA,
            source_set=BASE,
            input_tokens=32768,
            output_tokens=128,
            natural=True,
            sampling=dict(temperature=0.0, min_tokens=0, max_tokens=128, ignore_eos=True),
            shards=[-1],
            graph_mode="FULL_DECODE_ONLY",
            pages=520,
            chunk=8192,
            dispatch={"visible_devices": 1},
            arm="bf16",
            aiter_prefill=192,
            aiter_graph={"1": 48},
            warmup=[row],
            samples=samples,
        )
        verify_recall(run)
        with self.assertRaises(AssertionError):
            verify(run)
        for bad in (
            dict(case_set=BASE),
            dict(samples=samples[:-1]),
            dict(samples=[dict(samples[0], input_hash=samples[1]["input_hash"]), *samples[1:]]),
            dict(aiter_prefill=0),
            dict(chunk=32768),
        ):
            with self.assertRaises(AssertionError):
                verify_recall(dict(run, **bad))

    def test_extra_recall_pairing(self):
        from argparse import Namespace

        from extra_recall import plan

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Namespace(
                out=Path(tmp) / "confirm",
                gpu="one",
                inputs="cases",
                control="old-replay",
                chosen="new-replay",
                variant=1122,
            )
            calls = list(plan(cfg))
            self.assertEqual(len(calls), 5)
            self.assertTrue(all("--extra-recall" in row and "--limit" not in row for row in calls))
            for row, version, replay in zip(calls[3:], ("1099", "1122"), ("old-replay", "new-replay")):
                self.assertEqual(row[row.index("--variant") + 1], version)
                self.assertEqual(row[row.index("--verified") + 1], replay)
                self.assertEqual(row[row.index("--keys") + 1 : -1], ["8192", "16384", "24576", "32768"])
            cfg.variant = 1099
            with self.assertRaises(ValueError):
                list(plan(cfg))

    def test_audit_detects_shortcuts(self):
        row = {
            "audit": {
                "graph_replays": 127,
                "frozen_output_steps": 0,
                "scheduled_items": [8192] * 4 + [1] * 127,
            }
        }
        run = dict(
            complete=True,
            case_set="5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714",
            input_tokens=32768,
            output_tokens=128,
            natural=True,
            sampling=dict(temperature=0.0, min_tokens=0, max_tokens=128, ignore_eos=True),
            graph_mode="FULL_DECODE_ONLY",
            pages=520,
            chunk=8192,
            dispatch={"visible_devices": 1},
            arm="bf16",
            aiter_prefill=192,
            aiter_graph={"1": 48},
            warmup=[row],
            samples=[row] * 64,
            shards=[0],
        )
        verify(run)
        for k, v in (("graph_replays", 126), ("frozen_output_steps", 128), ("scheduled_items", [32768])):
            bad = dict(run, samples=[dict(audit=dict(row["audit"], **{k: v}))] + run["samples"][1:])
            with self.assertRaises(AssertionError):
                verify(bad)
        with self.assertRaises(AssertionError):
            verify(dict(run, aiter_prefill=0))


    def test_snapshot_cohort_capacity(self):
        from runner import snapshot_blocks
        base=["--snapshot-layers","0,1,22,23,33,42,43,45","--snapshot-cohort","2,5,9,17,23,29,34,40,45,50,56,62"]
        self.assertEqual(snapshot_blocks(base),4)
        self.assertEqual(snapshot_blocks(["--snapshot-layers","all"]+base[2:]),24)
        self.assertEqual(snapshot_blocks(["--snapshot-layers","all"]),2)
        for bad in (base[:-1]+["1,1"],base[:-1]+["64"],[base[0],"0,48"]+base[2:]):
            with self.assertRaises(AssertionError):
                snapshot_blocks(bad)

    def test_o_direct_needs_attributed_shadow(self):
        from o_contract import validate, matched, DIRECT
        from copy import deepcopy
        before=dict(out_rows=dict(binary={"1":dict(sha256="a"*64,size=1),
                                          "8192":dict(sha256="b"*64,size=1)},
                                   captured=48,calls=192,shadow=False,checked=False))
        after=deepcopy(before)
        h=after["out_rows"]
        h["binary"]["1"]["sha256"]="c"*64
        h["direct_mode"]=DIRECT
        ctrl=dict(h,checked=True)
        scan=dict(ctrl,shadow=True,rows=6096,scale_differences=0,code_differences=0,
                  direct_rows=6096,direct_changes=[0]*4)
        validate(ctrl,scan,h)
        matched(before,after)
        for bad in (dict(direct_rows=0),dict(direct_changes=[0,1,0,0]),
                    dict(direct_mode=[8,256,True])):
            with self.assertRaises(AssertionError):
                validate(ctrl,{**scan,**bad},h)
        with self.assertRaises(AssertionError):
            matched(before,dict(after,unexpected=True))
        h["binary"]["8192"]["size"]=2
        with self.assertRaises(AssertionError):
            matched(before,after)

    def test_o_row_shadow_checks_both_phases(self):
        from o_contract import validate
        bins={str(n):dict(sha256=("%064x"%n),size=88) for n in (1,8192)}
        control=dict(calls=192,captured=48,binary=bins,checked=True,shadow=False)
        shadow=dict(control,shadow=True,rows=6096,code_differences=0,scale_differences=0)
        sample=dict(control,checked=False)
        validate(control,shadow,sample)
        for override in (dict(code_differences=1),dict(scale_differences=1),dict(rows=6048),dict(shadow=False)):
            with self.assertRaises(AssertionError):
                validate(control,{**shadow,**override},sample)
        with self.assertRaises(AssertionError):
            validate(control,shadow,dict(sample,binary={"1":bins["1"]}))


if __name__ == "__main__":
    unittest.main()
