"""CPU checks for paired-panel bookkeeping. No device, model or private data needed."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = list(map(str, (HERE, ROOT / "benchmarks/kunlun_p800/evaluation",
                               ROOT / "src/lowbit_ops/backends/kunlun_p800/prefill")))
from analyse import speed_delta
from export import BINARIES, first
from stats import OLD, compare, previous
from study_run import order
import pv_features


class TestStudy(unittest.TestCase):
    def test_diagnostic_paths_can_coexist_on_windows(self):
        from casebook import case_filename
        import csv
        folder=HERE/"evidence/diagnosis/cases"
        paths=json.loads((folder/"transitions.json").read_bytes())
        self.assertEqual(len({case_filename(path).casefold() for path in paths}),len(paths))
        with (folder/"by_case.csv").open(encoding="utf8") as f:
            table={row["case"]:row for row in csv.DictReader(f)}
        for path in ("BNMC","BNmC"):
            with (folder/case_filename(path)).open(encoding="utf8") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),len(table))
            for row in rows:
                self.assertEqual(row["pattern"],"".join(table[row["case"]][a] for a in path))

    def test_default_selection_cannot_consume_validation(self):
        import stage,dev_panel
        self.assertEqual(stage.select_indices(None,"diagnostic"),dev_panel.ids())
        self.assertEqual(stage.select_indices(None,"unseen"),list(range(576)))
        self.assertEqual(stage.select_indices(None,"diagnostic",0,4),[0,1,2,3])
        self.assertEqual(stage.select_indices(None,"diagnostic",path=HERE/"dev24b.json"),
                         dev_panel.ids("a2"))
        for params in (dict(full=True),dict(n=48),dict(path=HERE/"dev48.json"),dict(start=8)):
            with self.assertRaises(ValueError):
                stage.select_indices(None,"unseen",**params)

    def test_final_driver_checks_programs_and_heat_before_launch(self):
        from stage import check_final_driver
        names={"EF":"portable","A":"bf16","B":"w8a8"}
        files={"unseen.py":"v","study_run.py":"r","study_worker.py":"w"}
        policy={"instrumentation":files, "runs":["EF","B","A"],"manifest":"val",
                "preheat_inputs":"old", "timeline":{k:["pre","post"] for k in names},
                "binaries":BINARIES}
        for name in names:
            cfg=dict(arms=name,panel="unseen",dataset="val",engine=names[name],
                     repeat=0,rotate=0,all_pages=False,pages=True,indices=list(range(576)),
                     timeline=["pre","post"],drivers={**files,"lock.json":"p"},preheat="old")
            receipt=BINARIES if name=="EF" else {}
            check_final_driver(cfg,receipt,policy)
            for change in (dict(arms="T"),dict(preheat="new"),dict(rotate=1),
                           dict(timeline=["pre","new"]),dict(indices=list(range(48))),
                           dict(drivers=dict(cfg["drivers"],extra="x")),dict(pages=False)):
                with self.assertRaises(AssertionError):
                    check_final_driver(dict(cfg,**change),receipt,policy)
            with self.assertRaises(AssertionError):
                check_final_driver(cfg,dict(receipt,early="new"),policy)

    def test_fixed_development_subset(self):
        import dev_panel
        dev_panel.check()
        full,left,right=dev_panel.select()
        self.assertEqual(len(set(full)),48)
        self.assertFalse(set(left).intersection(right))
        for half in (left,right):
            for slot in range(4):
                domains=json.loads(OLD.read_bytes())["domain_order"]
                self.assertCountEqual([domains[k] for k in half if k%4==slot],"HHSSLL")

    def test_quick_baselines_from_the_published_rows(self):
        import dev_panel
        from decompose import load
        from stats import DOMAINS
        rows=load(HERE/"evidence/diagnosis")
        for a,ref in {"A":[8,14,9],"B":[8,14,9],"E":[8,15,7],"F":[8,14,8]}.items():
            assert len(rows[a])==384
            self.assertEqual([sum(int(rows[a][i]["correct"]) for i in dev_panel.ids()
                                  if rows[a][i]["task"]==d) for d in DOMAINS],ref)

    def test_reverse_lut_cannot_be_staged_for_generation(self):
        import stage
        for name in ("R","r"):
            with self.assertRaisesRegex(ValueError,"Reverse LUT"):
                stage.make(None,None,None,name,[],0,0,True,"diagnostic")

    def test_conditional_projections(self):
        from decompose import run
        from casebook import ALPHABET
        self.assertEqual(set(ALPHABET),set("ABCDEFGHIJKLMNOPQRSTUVWXYZhkmnr"))
        self.assertEqual(len(set(ALPHABET)),len(ALPHABET))
        domains=["lookup","hotpot","squad","hotpot"]
        def uniform(y):
            return {i:dict(input_sha256=str(i),task=t,correct=str(y),page=str(i),aux=y)
                    for i,t in enumerate(domains)}
        hybrid={"N":uniform(0),"M":uniform(1),"m":uniform(0),"C":uniform(1)}
        d=run(hybrid)["upstream_orders"]
        self.assertEqual(d["projections"]["change"],1.)
        self.assertEqual(d["experts"]["change"],0.)
        self.assertEqual(d["interaction"]["change"],0.)

    def test_recovered_qkv_does_not_absorb_runtime_loss(self):
        from decompose import run
        def cases(v):
            return {i:dict(task=t,input_sha256=str(i),page=str(i),correct=str(v),aux=v)
                    for i,t in enumerate(("hotpot","lookup","squad"))}
        data={k:cases(int(k in "AKk")) for k in "AhHKkB"}
        r=run(data)["qkv_recovery"]
        self.assertEqual(r["weights_gain_and_bf16_cast"]["change"],-.5)
        self.assertEqual(r["activation_and_int8_implementation"]["change"],-.5)
        self.assertEqual(r["combined"]["change"],-1.)

    def test_change_zero_tail_only(self):
        import variant
        for name,expected in ((variant.LONG,4),(variant.SHORT,1),(variant.ORACLE,0),(variant.CODES,0)):
            src=(ROOT/name).read_text(encoding="utf8")
            rev=variant.variant(name,src,"reverse")
            guarded=variant.variant(name,src,"reverse_guard")
            self.assertEqual(guarded.count("18.8125f-"),expected)
            self.assertEqual(guarded.replace("18.8125f-","20.8125f-"),rev)
        import math
        self.assertLess(math.exp(-18.8125),2**-25)

    def test_device_pci_not_ordinal(self):
        from accuracy_device import select
        rows="".join(f"|  {i}  P800 OAM N/A | 00000000:0{i}:00.0 N/A | 0 |\n"
                     f"| N/A 35C N/A |   0MiB / 98304MiB | 0% |\n" for i in range(6))
        names="XPU 4: P800 OAM (UUID: test-sample-004)"
        nodes={"/dev/xpu7":"0000:04:00.0"}
        self.assertEqual(select(4,rows,names,nodes)["P800_DEVICE"],"/dev/xpu7")
        with self.assertRaises(ValueError):
            select(4,rows,names,nodes,reserve=6)
        with self.assertRaises(ValueError):
            select(4,rows.replace(" 0MiB"," 1MiB"),names,nodes,reserve=0)

    def test_replica_kept_separate(self):
        from auxiliary import check_cross
        x=dict(task="lookup",input_sha256="input",page="one",slot=1,output_sha256="left",correct=1,aux=1.)
        y=dict(x,output_sha256="right",page="two")
        r=check_cross({"P":{5:x}},{"P":{5:y}},"P")["P"]
        self.assertEqual(r["differences"],dict(page=[5],tokens=[5],grade=[],aux=[]))
        with self.assertRaises(AssertionError):
            check_cross({"P":{5:x}},{"P":{5:dict(y,slot=3)}},"P")

    def test_planning(self):
        from resolution import estimate, SIZES
        import math
        items = {k:dict(lost=2, gained=1, n=12) for k in SIZES}
        result = estimate(items)
        self.assertAlmostEqual(result["approx_null_se"],math.sqrt(sum(.25/n for n in SIZES.values()))/3)
        reverse = {k:dict(lost=1, gained=2, n=12) for k in SIZES}
        self.assertEqual(result,estimate(reverse))
        self.assertGreater(result["approx_detection_80"],result["approx_half_width_95"])

    def test_halves(self):
        import csv
        import halves
        with (HERE/"evidence/diagnostic/requests.csv").open(newline="") as f:
            tasks={int(r["case"]):r["task"] for r in csv.DictReader(f)}
        halves_ids=halves.split(tasks)
        self.assertEqual(set(halves_ids[0])|set(halves_ids[1]),set(range(384)))
        for j,ids in enumerate(halves_ids,1):
            self.assertEqual(ids,json.loads((HERE/f"subset{j}.json").read_bytes()))
            self.assertEqual(len(ids),192)
            self.assertTrue(all(i%4==key%4 for key,i in enumerate(ids)))

    def test_exact_macro_signs(self):
        from itertools import product
        import numpy as np
        import decision
        labels=np.array(["lookup","hotpot","hotpot","squad","squad","squad"])
        w=np.array([6,3,3,2,2,2])
        for d in ([1,0,0,1,-1,1],[-1,1,1,0,0,0],[0]*6,[1]*6):
            abs_stat=lambda v: abs(int(w@v))
            active=[weight for weight,x in zip(w,d) if x]
            combos=list(product((-1,1),repeat=len(active)))
            ref=sum(abs(sum(x*y for x,y in zip(s,active)))>=abs_stat(d) for s in combos)/len(combos)
            self.assertEqual(decision.swap_test(labels,np.array(d)),ref)

    def test_field_counts_are_not_em(self):
        import lookup_effect
        def cell(bits,n,correct):
            return dict(page="p",response_order=list(range(8)),em=correct,ordered=bits,found=bits,outputs=n)
        a={0:cell([1]*8,8,1),1:cell([1]*7+[0],8,0)}
        b={0:cell([1]*7+[0],8,0),1:cell([1]*8,9,0)}
        r=lookup_effect.compare(a,b)
        self.assertEqual(r["lost"]["wrong_fields"][1],1)
        self.assertEqual(r["delta_fields"]["change"],0)
        self.assertEqual(r["delta_em"]["change"],-.5)

    def test_shared_prefix(self):
        from trace_summary import predictions,layer_stats
        block=[dict(case=2,first_forced=1,first_natural=1,pre_eos=1,em_change=-1,
                    same_first=1,left_gap=.1,right_gap=0,l2_at_first=.03)]
        steps=[[2,1,0],[.1,0,1]]+[[5,3,1]]*126
        pred=predictions([dict(case=2,logits=dict(prefix=44,gap_series=steps))],block)
        self.assertEqual(pred["unchanged_choice_gap"]["n"],1)
        self.assertEqual(pred["changed_choice_gap"]["n"],1)
        self.assertEqual(pred["flip_ties"],1)
        summary=layer_stats([dict(routes=dict(weights_l2=.7,changed=3,count=12,
                                             small_margin=4,small_margin_changed=2))],False)
        self.assertEqual(summary["routes"]["tight_rate"],.5)
        self.assertEqual(summary["routes"]["other_rate"],.125)

    def test_disconnected_decode(self):
        from export import verify_o_consumer
        r=dict(layers=48,layer_changes=22,digest="a")
        for invalid in [{},{"o_consumer":[r,r]},{"o_consumer":[r,dict(r,layer_changes=0,digest="b")]}]:
            with self.assertRaises(AssertionError):
                verify_o_consumer(invalid)
        verify_o_consumer({"o_consumer":[r,dict(r,digest="b")]})

    def test_grid(self):
        import variant as v
        for kind in ("reverse", "shift"):
            for path in (v.LONG,v.SHORT,v.CODES,v.ORACLE):
                src = (ROOT/path).read_text(encoding="utf-8")
                out = v.variant(path,src,kind)
                if path.suffix == ".py":
                    compile(out,str(path),"exec")
                self.assertNotEqual(src,out)
                with self.assertRaises(AssertionError):
                    v.variant(path,out,kind)

    def test_attribution(self):
        from decompose import factor, paths
        t=["lookup","hotpot","squad","hotpot"]
        def arm(d):
            return {i:dict(input_sha256=str(i),task=t[i],correct=item,page="slot"+str(i))
                    for i,item in enumerate(d)}
        fake={"A":arm("0010"),"X":arm("0010"),"Y":arm("0010"),"B":arm("0000")}
        fit=factor(fake)
        self.assertEqual(fit["A_to_B"]["ci"],compare(t,[0,0,1,0],[0,0,0,0])["ci"])
        self.assertAlmostEqual(fit["interaction"]["change"],-1/3)
        self.assertAlmostEqual(fit["experts_two_orders"]["change"],-1/6)
        self.assertAlmostEqual(fit["projection_two_orders"]["change"],-1/6)
        self.assertEqual(paths(fake,"ABX")["transient"],1)
        from decompose import full_factor
        fake.update(H=arm("0010"),O=arm("0010"),J=arm("0010"),K=arm("0010"))
        code="PILGVSWQ"
        for bit,letter in enumerate("qkv"):
            inputs={name:arm("1111" if i&(1<<bit) else "0000") for i,name in enumerate(code)}
            fitted=full_factor(inputs,code,("q","k","v"))
            for k,result in fitted["permutation_average"].items():
                self.assertAlmostEqual(result["change"],float(k==letter))
                for edge,value in fitted["conditional"][k].items():
                    self.assertAlmostEqual(value["change"],float(k==letter))
        f=full_factor(fake)
        for key,effect in f["permutation_average"].items():
            self.assertAlmostEqual(effect["change"],-1/9)
        self.assertAlmostEqual(f["interactions"]["qkv_input_norm+o+expert"]["change"],-1/3)
        fake["X"][0]["page"]="another"
        with self.assertRaises(AssertionError):
            factor(fake)

    def test_all_pages(self):
        for g in range(4):
            seq = list(order(g,"EF",True,True,True))
            for j in range(4):
                positions = [[i%4 for i,(_,k,x) in enumerate(seq) if k==j and x==a] for a in "EF"]
                self.assertEqual(positions, [[j,j,(j-1)%4,(j-2)%4,(j-3)%4]]*2)

    def test_release(self):
        p = previous()
        self.assertEqual(json.loads(OLD.read_bytes())["binaries"], BINARIES)
        d = p["pairs"]
        self.assertAlmostEqual(d["AF"]["left"], .5625)
        self.assertAlmostEqual(d["BF"]["change"], -1/144)
        self.assertEqual(d["AB"]["by_domain"]["lookup"]["lost"], 11)
        self.assertEqual(d["BF"]["by_domain"]["hotpot"]["gained"], 3)
        self.assertAlmostEqual(d["AB"]["change"]+d["BF"]["change"], d["AF"]["change"])

    def test_allocation(self):
        first_arm = []
        for g in range(96):
            seq = list(order(g, "EF", True, True))
            self.assertEqual(len(seq), 24)
            first_arm.append("".join(s[2] for s in seq[:4]))
            for i in range(4):
                records = [(n%4, p, k) for n, (p, j, k) in enumerate(seq) if j == i]
                self.assertEqual([r[0] for r in records], [i]*4+[(i-1)%4]*2)
                self.assertEqual(records[1][2], records[2][2])
                self.assertEqual(records[0][2], records[3][2])
                self.assertNotEqual(records[0][2], records[1][2])
        self.assertTrue(all(x.count("E") == 2 for x in first_arm))
        self.assertTrue(all(v.count("F") == 48 for v in zip(*first_arm)))

    def test_panels(self):
        self.assertEqual(pv_features.POLICY, 29)
        try:
            for policy, wanted in ((29,[395,705]), (24,[0,0])):
                pv_features.POLICY = policy
                counts = [sum(count for l in range(48) for _,count in pv_features.intervals(l,n))
                          for n in (24576,32768)]
                self.assertEqual(counts, wanted)
        finally:
            pv_features.POLICY = 29

    def test_isolated_norm(self):
        from tempfile import TemporaryDirectory
        import shutil
        import aligned_norm as u
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest/u.DEST).mkdir(parents=True)
            for name in u.FILES:
                shutil.copyfile(ROOT/u.SRC/name,dest/u.DEST/name)
            receipt = u.files(ROOT,dest,write=True)
            self.assertEqual(u.files(ROOT,dest,write=False),receipt)
            body = (dest/u.DEST/u.RAW).read_text(encoding="utf-8")
            self.assertIn(u.SYMBOL,body)
            self.assertIn("0x8000u",body)
            self.assertIn("total += a * a + b * b",body)
            with self.assertRaises(AssertionError):
                u.files(ROOT,dest,write=True)

    def test_pv_norm_interaction(self):
        from unittest.mock import patch
        from decision import describe
        # Two perfectly aligned mixed-vs-float trials with no interaction.
        arms="ABEFZU"
        pair = {}
        data = {a:{} for a in arms}
        for i in range(12):
            for a in arms:
                arm=i%4
                seq=(i//4)*8+arm
                if ((arm%2)==0) != (a in "EZ"):
                    seq+=4
                data[a][i]=dict(case=i,task=("hotpot","squad","lookup")[i%3],
                    input_sha256=str(i),slot=arm,page=str(arm),seq=seq,
                    run="EF" if a in "EF" else "ZU",table="24" if a in "EZ" else "29",
                    correct=int(i>=3 or a in "FU"),wall_s=10.,prefill_s=9.,decode_s=1.)
                for b in arms:
                    if a<b:
                        pair[(i,a+b)] = (0,1)
        with patch("decision.load",return_value=data),patch("decision.forks",return_value=pair):
            result=describe("synthetic")
        self.assertAlmostEqual(result["interaction"]["change"],0.)
        self.assertAlmostEqual(result["contrasts"]["ZU"]["change"],.25)

    def test_panel_separation(self):
        from unittest.mock import patch
        from confirm import check_inputs

        def panel(stem, n_hotpot, n_squad, n_lookup):
            tasks = ["hotpot"]*n_hotpot + ["squad"]*n_squad + ["lookup"]*n_lookup
            return {a: {i: dict(input_sha256=stem+str(i), page=str(i%4), task=t,
                                correct=int(i%3==0)) for i,t in enumerate(tasks)} for a in "ABEF"}

        old = panel("old",192,96,96)
        new = panel("new",240,84,252)

        def verify():
            with patch("confirm.load",side_effect=[old,new]):
                return check_inputs("first","second")

        self.assertIs(verify(), new)
        new["F"][4]["page"] = "other"
        with self.assertRaises(AssertionError):
            verify()
        new["F"][4]["page"] = "0"
        for key in new:
            new[key][3]["input_sha256"] = old[key][0]["input_sha256"]
        with self.assertRaises(AssertionError):
            verify()

    def test_first_divergence(self):
        self.assertEqual(first([1]*128, [1]*127+[0]), 127)
        self.assertEqual(first([2]*128, [2]*128), -1)
        self.assertEqual(first([0]*128, [1]*128), 0)

    def test_macro_not_pool(self):
        r = compare(["squad","lookup","hotpot","hotpot"], [0,0,0,0], [1,0,0,0])
        self.assertAlmostEqual(r["change"], 1/3)

    def test_paired_page_interaction(self):
        import phase_effect
        import numpy as np
        tasks=np.array(["hotpot","hotpot","squad","lookup"])
        # PV improves a single hotpot question before the rotation. After
        # rotation the same question is lost. The other three are unchanged.
        y=np.array([[0,0,0,1],[1,0,0,1],[1,0,0,1],[0,0,0,1]])
        data=phase_effect.effect(tasks,y)
        self.assertAlmostEqual(data["primary"]["change"],1/6)
        self.assertAlmostEqual(data["shifted"]["change"],-1/6)
        self.assertAlmostEqual(data["interaction"]["change"],-1/3)
        self.assertAlmostEqual(data["average"]["change"],0)
        self.assertEqual(data["direction_counts"]["1"]["-1"],1)
        self.assertEqual(data["direction_counts"]["0"]["0"],3)

    def test_rotation_detects_wrong_fork(self):
        import phase_effect
        x=dict(input_sha256="test",task="lookup",output_sha256="a",before_eos=4,page="p",correct=0)
        y=dict(x,output_sha256="b",page="q")
        row=dict(first=6,by_eos=0,page_equal="False")
        result=phase_effect.compare_outputs({0:x},{0:y},{0:row})
        self.assertEqual(result["by_eos"],0)
        self.assertEqual(result["different"],1)
        with self.assertRaises(AssertionError):
            phase_effect.compare_outputs({0:x},{0:dict(y,correct=1)},{0:row})

    def test_wall_clock(self):
        arm = lambda x: [dict(prefill_s="2",decode_s="1",wall_s=str(x),input_sha256=str(i))
                         for i in range(8)]
        stats = speed_delta(arm(4.2), arm(4.1), draws=20)
        self.assertEqual(stats["n_faster"], 8)
        self.assertAlmostEqual(stats["saved_ms"][-1], 100.)
        self.assertEqual(stats["saved_ms"][:2], [0,0])
        with self.assertRaises(AssertionError):
            speed_delta(arm(4),arm(4)[::-1])


if __name__ == "__main__":
    unittest.main()
