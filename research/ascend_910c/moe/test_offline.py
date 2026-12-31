"""Lightweight checks against reviewed records. Run from a clean Git checkout."""
from pathlib import Path
from statistics import median
from collections import Counter
import hashlib
import json
import unittest

import bundle
import check_model
from trace_report import account

ROOT=Path(__file__).resolve().parent


def read(stem):
    return json.loads((ROOT/"evidence"/(stem+".json")).read_bytes())


class Records(unittest.TestCase):
    def test_trace_and_micro_use_the_accepted_objects(self):
        trial=read("ab95")
        trace=read("tr95")
        for field in ("attention","bundle","board","contract","trajectory","commit","compiled"):
            self.assertEqual(trial[field],trace[field])
        for tag in ("sg97","nz97","dv102"):
            micro=read(tag)
            self.assertEqual(micro["board"],trial["board"])
            self.assertEqual(set(micro["records"]),{"0","2","20","47"})
            for layer in micro["records"].values():
                self.assertEqual(len(layer["evidence"]),2)
                for e in layer["evidence"]:
                    self.assertTrue(e["graph"] and e["bitwise"])
                    if tag=="dv102":
                        self.assertEqual(e["from_step"],127)
                        self.assertFalse(e["tp"])
                        self.assertTrue(e["objects"])
                        self.assertLessEqual(set(e["objects"].values()),set(trial["compiled"].values()))
                        self.assertLess(max(e["fp16_l2"].values()),0.01)
                    else:
                        self.assertEqual(e["vector_digest"],trial["compiled"]["moe_activation.o"])
                        rec=e["stripes"]
                        self.assertEqual(rec["complete"],rec["collectives"])
                        self.assertEqual(rec["additional_weights"],0)
                        self.assertFalse(rec["packed"])  # continuous output at this boundary
                        self.assertEqual(rec["objects"],trial["audit"]["route16"][0]["actual"]["columns"]["objects"])

    def test_decode_distinct_weight_control(self):
        d=read("dstack105")
        trial=read("ab95")
        self.assertEqual(d["board"],trial["board"])
        q=d["records"]["stack48"]
        self.assertEqual(q["reps"],40)
        for e in q["evidence"]:
            self.assertTrue(e["bitwise"] and e["graph"])
            self.assertEqual((e["from_step"],e["distinct_layers"],e["steps"]),(127,48,1))
            self.assertLessEqual(set(e["objects"].values()),set(trial["compiled"].values()))
            self.assertAlmostEqual(e["expert_read_bytes"]["int8"]/2**20,864.)
            self.assertEqual(e["expert_read_bytes"]["fp16"],2*e["expert_read_bytes"]["int8"])
            self.assertLess(max(e["fp16_l2"].values()),.01)

    def test_packed_panel_replay(self):
        trial=read("ab95")
        data=read("tile102")
        for layer in data["records"].values():
            for ev in layer["evidence"]:
                self.assertTrue(ev["bitwise"] and ev["graph"])
                obj=ev["compiled"]
                self.assertEqual(obj["base"]["down"],trial["mixed_down"]["binary"])
                self.assertEqual(len({v["down"] for v in obj.values()}),len(obj))
                self.assertEqual({v["restore"] for v in obj.values()},{trial["mixed_down"]["restore"]})
                t=ev["logical_512"]
                self.assertEqual(t["rotate"]["gm_to_l1_weights"],t["reuse"]["gm_to_l1_weights"])
                self.assertEqual(t["rotate"]["gm_to_l1_activation"],t["base"]["gm_to_l1_activation"])
                self.assertLess(t["reuse"]["gm_to_l1_activation"],t["base"]["gm_to_l1_activation"])

    def test_two_schedules_one_handoff(self):
        run=read("ab104")
        formal=read("ab95")
        self.assertEqual(formal["compiled"],run["compiled"])
        self.assertEqual(formal["attention"],run["attention"])
        self.assertEqual(run["mixed_down"]["restore"],run["down_control"]["restore"])
        self.assertEqual(formal["mixed_down"]["binary"],run["down_control"]["binary"])
        self.assertNotEqual(run["mixed_down"]["binary"],run["down_control"]["binary"])
        for arm,key in (("route16","mixed_down"),("parent","down_control")):
            for worker in run["audit"][arm]:
                self.assertEqual(worker["loaded"]["down"],run[key]["binary"])
                self.assertEqual(worker["actual"]["down_exact"],worker["actual"]["coverage"])
                self.assertEqual(worker["actual"]["epilogue"]["mode"],"packed")
                cols=worker["actual"]["columns"]
                self.assertEqual(cols["collectives"],cols["complete"])
                self.assertEqual(cols["complete"],len(cols["parts"])*cols["layers"])
                self.assertEqual(cols["objects"][0]["restore"],run[key]["restore"])
        self.assertEqual(run["down_samples"]["pairs"],36)
        self.assertEqual(run["free_output"]["token_equal"],run["free_output"]["pairs"])

    def test_sliced_down_control(self):
        import sys
        import tempfile
        import make_columns
        sys.path.insert(0,str(ROOT.parent/"c8_orbit"))
        try:
            import prepare_moe as stage
        finally:
            sys.path.pop(0)
        recipes={n:stage.digest(ROOT/n) for n in ("make_columns.py","build_columns.sh")}
        def compile_mock(root, binary, restore):
            (root/"w512").mkdir(parents=True)
            files={}
            for name in ("col.mlir","store.cce","scaled.bc","scaled.o","restore.cce","restore.o"):
                path=root/"w512"/name
                path.write_bytes({"scaled.o":binary,"restore.o":restore}.get(name,b"ok"))
                files["w512/"+name]=stage.digest(path)
            spec=dict(files=files,generator=recipes,parents=make_columns.PINS,settings={"widths":[512]})
            (root/"index.json").write_text(json.dumps(spec))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=({"files":recipes},"route16",4)
            compile_mock(root/"ref",b"ref",b"tail")
            parent=stage.bind_mixed_down(root/"ref",root/"stage",*args,control=True)
            for n,x,r,msg in (("same",b"ref",b"tail","same binary"),
                              ("bad",b"other",b"changed","restore binary")):
                compile_mock(root/n,x,r)
                with self.assertRaisesRegex(ValueError,msg):
                    stage.bind_mixed_down(root/n,root/("stage-"+n),*args,parent=parent)
            compile_mock(root/"diff",b"new",b"tail")
            with self.assertRaisesRegex(ValueError,"metadata A/B"):
                stage.bind_mixed_down(root/"diff",root/"diff-stage",*args,parent=parent,meta_only=True)
            self.assertEqual((root/"stage/parent_parts/w512/scaled.o").read_bytes(),b"ref")

    def test_boundaries_of_stack_comparison(self):
        import sys
        from types import SimpleNamespace
        sys.path.insert(0,str(ROOT.parent/"c8_orbit"))
        try:
            from prepare_moe import comparison
        finally:
            sys.path.pop(0)
        s=SimpleNamespace(mode="pair",stack_control=None,down_control=None,
                          down_pairs=24,mixed_down="b",fold="tokens")
        self.assertEqual(comparison(s),("b","metadata_only"))
        s.down_control="a"
        with self.assertRaises(ValueError):
            comparison(s)
        s.stack_control="a"
        with self.assertRaises(ValueError):
            comparison(s)
        s.down_control=None
        self.assertEqual(comparison(s),("a","schedule_and_metadata"))
        s.mode="trace"
        with self.assertRaises(ValueError):
            comparison(s)
        s.mode="pair"
        s.fold=None
        with self.assertRaises(ValueError):
            comparison(s)
        s.stack_control=None
        s.down_control="c"
        self.assertEqual(comparison(s),("c",None))

    def test_single_change_in_model_fold(self):
        j=read("ab113")
        self.assertEqual(j["down_control"],j["mixed_down"])
        self.assertEqual(j["down_samples"]["pairs"],36)
        self.assertEqual(j["down_samples"]["token_equal"],36)
        self.assertEqual(j["down_samples"]["prefill_s"]["win"],36)
        self.assertGreater(j["down_samples"]["wall_s"]["ci95_ms"][0],0)
        for arm in ("parent","route16"):
            for rank,row in enumerate(j["audit"][arm]):
                self.assertEqual(row["rank"],rank)
                x=row["actual"]
                self.assertEqual(x["down_exact"],list(range(48)))
                self.assertEqual(x["columns"]["complete"],192)
                if arm=="route16":
                    self.assertEqual(x["columns"]["fold"],dict(exact=48,hits=48,kind="tokens",
                                                             binary=j["compiled"]["moe_fold.o"]))
                else:
                    self.assertNotIn("fold",x["columns"])

    def test_fold_metadata(self):
        trial=read("fold112b")
        self.assertEqual(set(trial["records"]),{"0","2","20","47"})
        fingerprints=set()
        for layer,entry in trial["records"].items():
            self.assertEqual(len(entry["evidence"]),2)
            for item in entry["evidence"]:
                self.assertTrue(item["bitwise"] and item["graph"])
                fingerprints.add(item["compiled"]["moe_fold"])
            self.assertEqual(entry["reps"],28)
            for name,samples in entry["per_rank_ms"].items():
                self.assertEqual(len(samples),entry["reps"])
                self.assertAlmostEqual(median(map(max,samples)),entry["stats"][name]["ms"])
            self.assertGreater(entry["stats"]["candidate"]["speedup"],1)
        self.assertEqual(len(fingerprints),1)

    def test_overlap_accounting(self):
        import overlap
        # Duplicate HCCL/device annotations and an overlapping projection.
        results=overlap.separate([(0,6,"down"),(4,7,"tp"),(4,7,"tp"),
                                  (7,8,"gate_up"),(7,9,"swiglu")],0,10)
        self.assertEqual(results["tp_with_down_chain"],2)
        self.assertEqual(results["tp_without_down_chain"],1)
        self.assertEqual(results["gate_swiglu"],1)
        self.assertEqual(results["swiglu_only_vs_gate"],1)
        self.assertEqual(results["gap"],1)
        for s in ("survey4","tr55","tr85"):
            data=read(s+"-overlap")
            for phase in data.values():
                for event in phase["records"].values():
                    d=event["ms"]
                    self.assertAlmostEqual(d["swiglu"],d.get("gate_swiglu",0)+d["swiglu_only_vs_gate"])
                    self.assertAlmostEqual(d["tp"],d.get("tp_with_down_chain",0)+d["tp_without_down_chain"])

    def test_activation_replay(self):
        data=read("act90")
        self.assertEqual(set(data["records"]),{"0","2","20","47"})
        for s in data["records"].values():
            self.assertNotIn("single:deq0",s["stats"])
            for k in ("single","act","chain"):
                self.assertGreater(s["stats"][k+":skew256"]["ms"],0)
            for e in s["evidence"]:
                self.assertTrue(e["bitwise_timed"] and e["graph"])
                self.assertGreater(e["rejected_both_ranks"]["deq0"]["code"],0)
                self.assertEqual(e["rejected_both_ranks"]["deq0"]["scale"],0)

    def test_activation_entry(self):
        from vector_option import resolve
        import tempfile
        with tempfile.TemporaryDirectory() as f:
            obj=Path(f)/"a"
            data=b"moe_swiglu_test42\x00moe_swiglu_deq0\x00"
            obj.write_bytes(data)
            sig=hashlib.sha256(data).hexdigest()
            self.assertEqual(resolve("test42",obj,sig),"moe_swiglu_test42")
            for k in ("test4","alfa","../test","deq0"):
                with self.assertRaises(ValueError):
                    resolve(k,obj,sig)
            with self.assertRaises(ValueError):
                resolve("test42",obj,"invalid")

    def test_panel_separation(self):
        info=read("panel-identity")
        self.assertEqual(info["common"],0)
        self.assertEqual(info["unique"],768)
        self.assertEqual(info["first"]["tokenizer"],info["second"]["tokenizer"])
        self.assertNotEqual(info["first"]["input_list"],info["second"]["input_list"])
        for spec in ("first","second"):
            self.assertEqual(set(info[spec]["domains"].values()),{96})
            self.assertIn(info[spec]["questions"],(ROOT/"PROTOCOL.md").read_text(encoding="utf8"))

    def test_candidate_instructions(self):
        rec=read("ir98")
        ab=read("ab95")
        self.assertEqual(rec["objects"],ab["compiled"])
        self.assertTrue(all(v["slots"]==v["unavailable"] for v in rec["listing"].values()))
        self.assertEqual(sum(d["slots"] for d in rec["listing"].values()),13707)
        cube=rec["llvm"]["moe_cube.bc"]["calls"]
        for tag in ("moe_gate_stream","moe_down_stripe160"):
            self.assertIn("MAD.s8",cube[tag])
            self.assertIn("FIX.L0C.TO.OUT.s32",cube[tag])
        k=ab["audit"][ab["choice"]][0]["actual"]["activation"]["symbol"]
        act=rec["llvm"]["moe_activation.bc"]["calls"][k]
        self.assertIn("VCGMAX.f16",act)
        self.assertIn("VDIV.f32",act)

    def test_odd_final_panel_bundle(self):
        from panel_tiles import traffic
        # Includes empty experts, singleton groups and incomplete grid tails.
        for b in (1,8,16,32):
            for n in (1,3,8,63,128,129,510,2048):
                sz=[n,0,n*3+1,129,n//2,7,1024]
                off=traffic(sz,b,"off")
                swap=traffic(sz,b,"rotate")
                reuse=traffic(sz,b,"reuse")
                spans=traffic(sz,b,"spans")
                pairs=traffic(sz,b,"pairs")
                self.assertEqual(pairs["activation_reuse"],pairs["row_tiles"])
                self.assertLessEqual(pairs["gm_to_l1_activation"],spans["gm_to_l1_activation"])
                self.assertEqual(spans["tasks"],pairs["tasks"])
                self.assertEqual(off["tasks"],reuse["tasks"])
                self.assertEqual(swap["gm_to_l1_weights"],reuse["gm_to_l1_weights"])
                self.assertLessEqual(reuse["logical_bytes"],swap["logical_bytes"])
                self.assertGreaterEqual(reuse["gm_to_l1_activation"],sum(sz)*384)

    def test_striped_graph_op(self):
        for tag in ("sg82","nz82"):
            s=read(tag)
            self.assertEqual(set(s["records"]),{"0","2","20","47"})
            for data in s["records"].values():
                self.assertEqual(data["reps"],20)
                for e in data["evidence"]:
                    self.assertTrue(e["graph"] and e["bitwise"])
                    self.assertFalse(e["stripes"]["packed"])
                    self.assertEqual(e["stripes"]["complete"],e["stripes"]["collectives"])
                    if tag=="nz82":
                        self.assertLess(max(e["fp16_l2"].values()),0.01)

    def test_overlap_comparison(self):
        for name in ("survey4","tr85"):
            t=read(name+"-trace")
            w=read(name+"-overlap")
            for section in ("prefill","decode"):
                d=t[section]["typical_ms"]
                e=w[section]["median_ms"]
                self.assertAlmostEqual(e["span"],d["span_ms"],places=4)
                self.assertLess(abs(sum(d["exposed_ms"].values())-d["span_ms"]),0.03)
                if section=="prefill":
                    self.assertGreater(e["gate_swiglu"],0)
                    if name=="tr85":
                        self.assertGreater(e["tp_with_down_chain"],0)

    def test_clean_activation_crossover(self):
        d=read("ab95")
        self.assertEqual(d["attention"],check_model.EXPECTED)
        self.assertEqual(d["commit"][:8],"aa78c36d")
        self.assertEqual(d["contract"]["input_tokens"],32768)
        self.assertEqual(d["contract"]["output_tokens"],128)
        for kind,count in (("samples",24),("activation_samples",36),("free_output",8)):
            z=d[kind]
            self.assertEqual(len(z["timings_ms"]),count)
            self.assertEqual(z["token_equal"],count)
            self.assertEqual(z["reference"],"previous" if kind=="activation_samples" else "base")
            for i,r in enumerate(z["timings_ms"]):
                self.assertEqual(r[:2],[1-i%2,1])
                self.assertGreaterEqual(r[4]+1e-5,r[2]+r[3])
                self.assertGreaterEqual(r[7]+1e-5,r[5]+r[6])
            for i,m in enumerate(check_model.KEYS):
                before=[r[i+2] for r in z["timings_ms"]]
                after=[r[i+5] for r in z["timings_ms"]]
                delta=[a-b for a,b in zip(before,after)]
                self.assertAlmostEqual(median(before),z[m]["base_ms"],places=5)
                self.assertAlmostEqual(median(after),z[m]["candidate_ms"],places=5)
                self.assertAlmostEqual(median(delta),z[m]["saved_ms"],places=5)
                self.assertEqual(sum(t>0 for t in delta),z[m]["win"])
        for i in range(2):
            active=d["audit"][d["choice"]][i]
            prior=d["audit"]["previous"][i]
            baseline=d["audit"]["base"][i]
            a=active["actual"]
            self.assertEqual(a["columns"],prior["actual"]["columns"])
            self.assertEqual(a["graph"],prior["actual"]["graph"])
            self.assertEqual(a["activation"]["verified"],list(range(active["layers"]["gate"])))
            self.assertEqual(active["loaded"]["vector"],d["compiled"]["moe_activation.o"])
            self.assertEqual(baseline["loaded"]["vector"],prior["loaded"]["vector"])
            self.assertNotEqual(active["loaded"]["vector"],prior["loaded"]["vector"])
            self.assertEqual(active["loaded"]["down"],prior["loaded"]["down"])

    def test_ab85_ready(self):
        record=read("ab85")
        self.assertEqual(record["commit"][:8],"942beff7")
        self.assertEqual(record["attention"][:12],"6592cdc84f13")
        self.assertEqual(record["contract"]["graph"],"FULL_DECODE_ONLY")
        for group,pairs in (("samples",24),("down_samples",18),("free_output",6)):
            data=record[group]
            self.assertEqual((data["pairs"],data["token_equal"]),(pairs,pairs))
        for worker in record["audit"]["route16"]:
            a=worker["actual"]
            self.assertEqual(a["graph"]["proof"]["router_forms"],["aten::matmul"])
            self.assertEqual(a["graph"]["proof"]["layers"]["router"],48)
            self.assertEqual(a["epilogue"]["verified"],96)
            self.assertEqual(a["columns"]["complete"],192)

    def test_ab78_proof(self):
        record=read("ab78")
        self.assertEqual(record["attention"][:12],"6592cdc84f13")
        self.assertEqual(record["contract"]["prefill_chunk"],32768)
        self.assertEqual(record["samples"]["pairs"],16)
        self.assertEqual(record["down_samples"]["pairs"],12)
        self.assertEqual(record["free_output"]["token_equal"],4)
        for worker in record["audit"][record["choice"]]:
            layers=worker["layers"]["tp"]
            ep=worker["actual"]["epilogue"]
            self.assertEqual(ep["mode"],"packed")
            self.assertEqual(ep["verified"],layers*2)
            self.assertEqual(ep["qkv_links"]+ep["after_tp"],layers)
            self.assertEqual(ep["post"],layers)
            col=worker["actual"]["columns"]
            self.assertEqual(col["complete"],len(col["parts"])*layers)
            self.assertEqual(col["collectives"],col["complete"])
            self.assertEqual(col["additional_weights"],0)
            self.assertTrue(col["packed"])

    def test_package(self):
        import tarfile
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dst=Path(d)/"bundle.tgz"
            pin=bundle.pack(dst)
            with tarfile.open(dst) as archive:
                data=archive.extractfile("sources.json").read()
                self.assertEqual(hashlib.sha256(data).hexdigest(),pin)
                spec=json.loads(data)
                self.assertEqual(spec["base"],bundle.START)
                self.assertEqual(set(spec["files"])|{"sources.json"},set(archive.getnames()))
                for n,h in spec["files"].items():
                    self.assertEqual(n,Path(n).name)
                    self.assertEqual(hashlib.sha256(archive.extractfile(n).read()).hexdigest(),h)

    def test_production_attention(self):
        hits=read("paired-board3")["zw"]["hits"]
        self.assertEqual(len(hits),2)
        for rank in hits:
            self.assertEqual(rank[check_model.EXPECTED],108)
        self.assertEqual(read("graph68")["context"],32768)

    def test_concurrent_accounting(self):
        actual,visible=account([(0,15,"gate_up"),(3,18,"swiglu")],0,20)
        self.assertEqual(sum(actual.values()),30)
        self.assertEqual(sum(visible.values()),20)
        self.assertEqual(visible["swiglu"],3)
        self.assertEqual(visible["gap"],2)

    def test_torch_replay_full(self):
        rows=read("all67")
        self.assertEqual({row["layer"] for row in rows},{0,2,20,47})
        for row in rows:
            self.assertTrue(row["transport_exact"])
            self.assertEqual(row["tp"]["tp_same_activations"]["different"],0)
            self.assertEqual(len(row["ranks"]),2)
            for rank in row["ranks"]:
                self.assertEqual(rank["route_code"]["elements"],32768*8*2048)
                self.assertEqual(rank["swiglu_code"]["elements"],32768*8*384)
                self.assertEqual(rank["local_same_activations"]["different"],0)
            for section in row["ranks"]+[row["tp"]]:
                self.assertLess(max(x["l2"] for x in section.values()),.01)

    def test_prefill(self):
        for layer in read("reference10"):
            self.assertLess(layer["worst_l2"],.01)
            self.assertTrue(layer["all_tp_exact"])

    def test_torch_decode(self):
        ref=read("ref53b")
        self.assertEqual(list(range(48)),[r["layer"] for r in ref["ledger"]])
        self.assertLess(max(r["l2"] for r in ref["stages"].values()),.01)
        for k in ("selected_id","down_i32","gate_up_i32","tp"):
            self.assertEqual(ref["stages"][k]["different"],0)

    def test_decode_ab(self):
        for r in read("dc46-compare"):
            self.assertEqual(r["layers"],48)
            self.assertEqual(len(r["total"]),19)
            self.assertEqual(sum(r["different"].values()),0)

    def test_router_terminal_decode(self):
        run=read("dc83")
        self.assertEqual(run["trajectory"],read("dec34")["trajectory"])
        for w in run["audit"][run["choice"]]:
            g=w["actual"]["graph"]["proof"]
            self.assertEqual(g["options"]["router"],"vweave")
            self.assertEqual(g["layers"]["router"],48)
            self.assertTrue(g["router_forms"])
            self.assertEqual(g["extra_weight_bytes"],0)
        for rec in read("dc83-compare"):
            self.assertEqual(len(rec["total"]),19)
            self.assertTrue(rec["bitwise"])
            self.assertEqual(sum(rec["different"].values()),0)
        for metric in read("dc83-ref")["stages"].values():
            self.assertLess(metric["l2"],.01)

    def test_graph_and_bindings(self):
        run=read("dc46")
        self.assertEqual(run["trajectory"],read("dec34")["trajectory"])
        for arm in ("base","route16"):
            for rank,w in enumerate(run["audit"][arm]):
                self.assertEqual(w["rank"],rank)
                self.assertEqual(set(w["layers"].values()),{48})
                g=w["actual"]["graph"]
                self.assertEqual(g["tag"],"down" if arm=="base" else "moe")
                if arm!="base":
                    self.assertEqual(set(g["proof"]["layers"].values()),{48})
                    self.assertEqual(g["proof"]["extra_weight_bytes"],0)
                    self.assertTrue(set(g["proof"]["objects"].values())<=set(run["compiled"].values()))

    def test_fixed(self):
        for path in (ROOT/"evidence").glob("*.json"):
            run=json.loads(path.read_bytes())
            if not isinstance(run,dict) or not isinstance(run.get("samples"),dict):
                continue
            if "timings_ms" not in run["samples"]:
                continue
            self.assertEqual(run["attention"],check_model.EXPECTED)
            pairs=run["samples"]
            items=pairs["timings_ms"]
            self.assertEqual(len(items),pairs["pairs"])
            self.assertEqual([v[0] for v in items],[1-i%2 for i in range(len(items))])
            self.assertEqual(sum(v[1] for v in items),len(items))
            for i,k in enumerate(check_model.KEYS):
                a=[v[2+i] for v in items]
                b=[v[5+i] for v in items]
                for what,value in (("base_ms",median(a)),("candidate_ms",median(b)),
                                   ("saved_ms",median(x-y for x,y in zip(a,b)))):
                    self.assertAlmostEqual(value,pairs[k][what],delta=.000002)

    def test_mixed_down_replay(self):
        layers=read("tune54a")["records"]
        self.assertEqual(set(layers),{"20","0","2","47"})
        evidence=set()
        for item in layers.values():
            self.assertEqual(len(item["evidence"]),2)
            for variant in item["evidence"]:
                self.assertTrue(variant["bitwise"])
                self.assertNotEqual(variant["compiled"]["base"],variant["compiled"]["c16"])
                evidence.add(variant["compiled"]["c16"])
        self.assertEqual(len(evidence),1)

    def test_column_parity(self):
        run=read("ab63")
        self.assertEqual(run["samples"]["pairs"],12)
        for row in run["audit"][run["choice"]]:
            col=row["actual"]["columns"]
            self.assertEqual(col["collectives"],col["complete"])
            self.assertEqual(col["complete"],col["layers"]*len(col["parts"]))
            self.assertEqual(col["additional_weights"],0)
            self.assertEqual(col["objects"][0]["down"],run["mixed_down"]["binary"])
            self.assertEqual(col["objects"][0]["restore"],run["mixed_down"]["restore"])
            self.assertEqual(row["actual"]["down_exact"],list(range(col["layers"])))

    def test_order_sensitive_router(self):
        data=read("probe77")
        self.assertEqual(len(data["records"]),4)
        for layer in data["records"].values():
            for run in layer["evidence"]:
                test=run["differences"]["vweave"]
                self.assertEqual((test["rows"],test["n"],test["topk_id"],test["topk_prob"]),(4096,0,0,0))
                self.assertEqual(run["probe"]["variants"]["vweave"],[0]*8)
                self.assertGreater(sum(run["probe"]["variants"]["vsnake"]),0)

    def test_residual_paths(self):
        cases=read("norm75")["records"]
        self.assertEqual(set(cases),{"0","2","20","47"})
        for case in cases.values():
            self.assertEqual(len(case["evidence"]),2)
            for rank in case["evidence"]:
                self.assertEqual(set(rank["full"]),{"base","direct","packed"})
                for test in rank["full"].values():
                    self.assertEqual(test["output"]["elements"],32768*2048)
                    self.assertEqual(sum(v["different"] for v in test.values()),0)

    def test_panel_rejects_changed_worker(self):
        from score_panel import check_worker
        w=dict(loaded=dict(plan="plan",down="digest"),actual=dict(algorithm="independent"),
               layers=dict(dispatch=48,gate=48,down=48,tp=48))
        p=dict(typed=127,plan="plan",algorithm="independent",layers=w["layers"],orbit=108,
               covered=144,down="digest",objects={},graph={})
        check_worker(p,w,2)
        check_worker({**p,"columns":{}},w,3)
        with self.assertRaises(AssertionError):
            check_worker({**p,"columns":{"layers":0}},w,3)
        for key,value in (("typed",126),("orbit",99),("covered",1440),("graph",{"tag":"other"}),
                          ("objects",{"act":"other"}),("down","other"),("layers",{"tp":48})):
            with self.assertRaises(AssertionError):
                check_worker({**p,key:value},w,2)

    def test_activation_sweep(self):
        import activation_options as variants
        original=variants.BASE.read_text(encoding="utf8")
        code=variants.emit(original,variants.CANDIDATES)
        self.assertIn("Temp<=Fill",code)
        for k in variants.CANDIDATES:
            self.assertEqual(code.count(f"ACT(moe_swiglu_{k},"),1)
        for bad in [("fork;",(0,0,0,1,-1)),("bounds",(128,0,256,1,-1)),
                    ("unaligned",(16,0,0,0,1)),("badtype",(0,0,0,1,2))]:
            with self.assertRaises(ValueError):
                variants.emit(original,dict([bad]))
        with self.assertRaises(ValueError):
            variants.emit(original.replace("X=U+F+Skew","X=U"),variants.CANDIDATES)

    def test_profiled_build(self):
        anchor=read("ab95")
        for key in ("tr95","tm95"):
            x=read(key)
            for k in ("attention","commit","bundle","compiled","mixed_down"):
                self.assertEqual(anchor[k],x[k])
            for i in range(2):
                for field in ("vector","down","cube"):
                    self.assertEqual(x["audit"]["route16"][i]["loaded"][field],
                                     anchor["audit"]["route16"][i]["loaded"][field])
        z=read("tr95-overlap")["prefill"]["median_ms"]
        self.assertAlmostEqual(z["tp"],z["tp_with_down_chain"]+z["tp_without_down_chain"],places=4)
        self.assertAlmostEqual(z["swiglu"],z["gate_swiglu"]+z["swiglu_only_vs_gate"],places=4)
        self.assertAlmostEqual(z["span"],read("tr95-trace")["prefill"]["typical_ms"]["span_ms"],places=4)
        new=anchor["audit"]["route16"][0]["actual"]["activation"]["symbol"]+"_0"
        self.assertIn(new,read("tr95-pipes")["prefill"]["median"])
        self.assertIn(new,read("tm95-memory")["prefill"]["median"])

    def test_release_evidence(self):
        x=read("dependency103")
        self.assertTrue(x["same_aggregate"] and x["ranks"]==2)
        records=x["records"].values()
        self.assertEqual(sum(r["current"][-2]["available_rows"] for r in records),881500)
        self.assertEqual(sum(r["current"][-2]["intact_rows"] for r in records),4)
        for r in records:
            self.assertEqual(r["current"][-1]["intact_tiles"],r["independent"]["1"]["tiles"])
            self.assertEqual(r["current"][-1]["tokens"],32768)
            self.assertEqual(r["current"][-1]["intact_rows"],262144)
            self.assertGreaterEqual(r["independent"]["8"]["tiles"],r["independent"]["2"]["tiles"])
            self.assertLess(r["traffic_512"]["reuse_16"]["logical_bytes"],
                            r["traffic_512"]["off_16"]["logical_bytes"])

    def test_board_observer(self):
        from tempfile import TemporaryDirectory
        from board_sample import count
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            with self.subTest("proc cgroup"):
                for pid,cid in [(100,"a"*64),(200,"b"*64),(300,"?")]:
                    (p/str(pid)).mkdir()
                    (p/str(pid)/"cgroup").write_text("0::/docker/"+cid)
                line=" Process id: 100 Process id:200 Process id: 300 Process id:400 Process id:100 "
                self.assertEqual(count(line,"a"*64,p),[1,1,2])
                self.assertEqual(count("No process in device.","a"*64,p),[0,0,0])
                self.assertEqual(count("driver error","a"*64,p),[0,0,1])

    def test_down_readiness(self):
        import down_dependence as dep
        # Token 0 uses a late expert. Of expert 0's three rows, only
        # the tail is ready at the intermediate cutoff. Moving it
        # into an incomplete first tile makes the ready count drop.
        ids=[[0,2],[0,3],[0,1]]
        order=[0,2,4,5,1,3]
        a=dep.schedule(ids,order,[3,1,1,1],[0,1,2,3],group=2,tile=2)
        self.assertEqual((a[0]["tokens"],a[0]["intact_rows"],a[0]["ordered_rows"],
                          a[0]["optimal_at_cut"]),(1,2,1,2))
        self.assertEqual((a[-1]["intact_tiles"],a[-1]["intact_rows"]),(5,6))
        self.assertEqual(dep.independent_batches(ids,4,1,2)["tiles"],5)
        self.assertEqual(dep.independent_batches(ids,4,3,2)["tiles"],6)

    def test_clean_incremental_recipe(self):
        x=read("ab121")
        self.assertEqual(x["contract"],read("ab95")["contract"])
        self.assertEqual(x["compiled"]["moe_activation.o"],read("ab95")["compiled"]["moe_activation.o"])
        self.assertEqual(x["mixed_down"],x["down_control"])
        self.assertEqual(x["mixed_down"]["binary"],read("ab104")["mixed_down"]["binary"])
        self.assertEqual(x["compiled"]["moe_fold.o"],read("ab113")["compiled"]["moe_fold.o"])
        for name in ("route16","parent"):
            for auditor in x["audit"][name]:
                a=auditor["actual"]
                self.assertEqual(a["down_exact"],list(range(48)))
                col=a["columns"]
                self.assertEqual(col["complete"],len(col["parts"])*auditor["layers"]["tp"])
                self.assertEqual("fold" in col,name=="route16")
                if name=="route16":
                    self.assertEqual(col["fold"]["exact"],auditor["layers"]["down"])
        self.assertEqual((x["samples"]["pairs"],x["down_samples"]["pairs"]),(24,24))
        self.assertEqual(x["free_output"]["token_equal"],8)

    def test_full_boundary_accounting(self):
        from analysis.layer_metrics import maxima
        raw=read("all67")
        m=maxima(raw,[0,2,20,47])
        self.assertEqual(m["shared_gain"]["rank"],"1")
        self.assertEqual(m["shared_gain"]["layer"],20)
        self.assertGreater(m["shared_gain"]["l2"],m["swiglu_restored"]["l2"])
        self.assertLess(max(x["l2"] for x in m.values()),.01)
        with self.assertRaises(ValueError):
            maxima(raw)
        del raw[0]["ranks"][1]["shared_gain"]
        with self.assertRaises(ValueError):
            maxima(raw,[0,2,20,47])

    def test_late_subgraph_and_operator_boundaries(self):
        pin=read("ab113")["compiled"]["moe_activation.o"]
        for tag in ("nz116","sg117"):
            group=read(tag)
            self.assertEqual(set(group["records"]),{"0","2","20","47"})
            for layer in group["records"].values():
                self.assertEqual(len(layer["evidence"]),2)
                for e in layer["evidence"]:
                    self.assertTrue(e["graph"] and e["bitwise"])
                    self.assertEqual(e["vector_digest"],pin)
                    if tag=="nz116":
                        self.assertFalse(e["dispatch_histogram_local"])
                        self.assertTrue(e["dispatch_histogram_tp"])
                        self.assertLess(max(e["fp16_l2"].values()),0.01)
                    else:
                        self.assertTrue(e["router_included"])
                        self.assertEqual(set(layer["stats"]),{"base","route16","tokens","ahead"})

    def test_activation_window_probes(self):
        from vector_option import resolve
        with self.assertRaisesRegex(ValueError,"restricted"):
            resolve("recprobe",None,None)
        for layer in read("act120")["records"].values():
            self.assertEqual(len(layer["evidence"]),2)
            for e in layer["evidence"]:
                self.assertTrue(e["graph"] and e["bitwise_timed"])
                self.assertFalse(e["rejected_both_ranks"])
            for name in ("single","act","chain"):
                for key in ("skew256","gatepack","rowpack","uppack"):
                    self.assertGreater(layer["stats"][name+":"+key]["ms"],0)

    def test_short_panel(self):
        j=read("pa39-panel")
        self.assertEqual(Counter(x[1] for x in j["pairs"]),dict.fromkeys(j["panel"]["domains"],2))
        self.assertEqual([median(r[t] for r in j["pairs"]) for t in (5,6,7)],j["median_ms"])


if __name__=="__main__":
    unittest.main()
