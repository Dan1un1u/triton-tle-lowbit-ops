"""A second board may shard a score check but must never supply speed data."""
import copy
import unittest

import quality_only as q
import dev_trend as trend


def make_panel():
    data = dict(complete=True, natural=True, shards=list(range(6)), case_set=q.PRIMARY,
                arm="native", graph_mode="FULL_DECODE_ONLY", input_tokens=32768,
                output_tokens=128, chunk=8192, pages=520,
                dispatch=dict(visible_devices=1, device="BW", rank=0, pci_bus_id=42,
                              schemes={"CompressedTensorsW8A8Int8":96},
                              quant_methods={"CompressedTensorsW8A8Int8MarlinMoEMethod":48}),
                options=dict(max_num_seqs=1,tensor_parallel_size=1,enable_prefix_caching=False,
                             enforce_eager=False,enable_chunked_prefill=True,max_num_batched_tokens=8192,
                             max_model_len=32896,quantization="slimquant_marlin"),
                sampling=dict(temperature=0.,min_tokens=0,max_tokens=128,ignore_eos=True))
    data["samples"] = [
        dict(shard=i//64,index=i%64,input_hash=f"{i:064x}",output_hash="0"*64,
             domain=["hotpot","squad","hotpot","lookup"][i%4],wall_s=123,
             audit=dict(rank=0,graph_replays=127,frozen_output_steps=0,
                        scheduled_items=[8192]*4+[1]*127+[0]),
             score=dict(correct=True,response_tokens=50,
                        **(dict(fields=1.) if i%4==3 else dict(answer_sha="f"*64,token_f1=1.))))
        for i in range(384)]
    return data


class SavedDevelopmentAnswers(unittest.TestCase):
    def test_two_workers_agree_with_the_cached_native_control(self):
        from pathlib import Path
        import hashlib
        folder=Path(__file__).with_name("evidence")
        summary=q.read(folder/"m265-development.json")
        spare=q.read(folder/"m265-spare.json")
        costs=q.read(folder/"m265-cost.json")
        self.assertTrue(spare["quality_only"])
        self.assertFalse(spare["timing_eligible"] or spare["independent"])
        self.assertEqual(spare["split"],"development16")
        self.assertEqual(spare["selector"],hashlib.sha256(
            Path(q.__file__).with_name("quality_slice.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest())
        self.assertEqual((spare["prompts"],spare["graph_replays_per_prompt"]),(16,127))
        self.assertEqual(spare["boards"],[dict(count=8,shards=[0],slot=i) for i in range(2)])
        self.assertGreaterEqual(spare["idle_before"]-len(spare["boards"]),2)
        self.assertEqual(spare["frozen_digest"],summary["control_receipt"])
        self.assertEqual(spare["image"],summary["image"])
        self.assertEqual(len(set(spare["receipts"])),2)
        self.assertEqual(spare["receipts"],costs["receipts"])
        self.assertEqual(spare["frozen_digest"],costs["control"])
        self.assertFalse(costs["timing_eligible"] or costs["paired_timing"])
        self.assertLessEqual(costs["parallel_to_saved_s"],costs["pool_elapsed_s"])
        self.assertEqual(costs["pool_elapsed_s"],spare["batch_elapsed_s"])
        for task,n in q.SMALL.items():
            saved=spare["scores"][task]
            self.assertEqual(saved["reference_hits"],summary["compared_to_native"]["native"]["domains"][task]["hits"])
            self.assertEqual(saved["n"],n)
            self.assertEqual(saved["pooled_hits"],saved["reference_hits"])
            self.assertEqual((saved["output_changed"],saved["score_changed"]),(0,0))

    def test_paired_screen_only(self):
        from pathlib import Path
        folder=Path(__file__).with_name("evidence")
        existing=q.read(folder/"m260dev.json")
        lock=q.read(folder/"m260selection.json")
        signed=q.read(folder/"m265-development.json")
        self.assertTrue(existing["development"])
        self.assertEqual(signed["source"],lock["identity"]["source"])
        self.assertEqual(signed["pair_receipt"],existing["source"])
        self.assertEqual(signed["pair_receipt"],lock["precheck"]["development"])
        self.assertEqual(signed["bf16_receipt"],existing["reference"])
        self.assertFalse(signed["timing_eligible"] or signed["independent"])
        self.assertEqual(signed["denominator"],16)
        names=signed["compared_to_native"]
        self.assertEqual(set(names),{"native","s296","bf16",signed["candidate"]})
        for name,stats in names.items():
            self.assertEqual(stats["n"],16)
            self.assertEqual(stats["hits"],names["native"]["hits"]+stats["gained"]-stats["lost"])
            self.assertEqual({k:v["n"] for k,v in stats["domains"].items()},q.SMALL)
            for counter in ("n","hits","gained","lost","output_changed"):
                self.assertEqual(sum(v[counter] for v in stats["domains"].values()),stats[counter])
            if name!="native":
                self.assertEqual({k:v["hits"] for k,v in stats["domains"].items()},
                                 existing["arms"][name]["correct"])
        self.assertEqual(signed["compared_to_s296"]["output_changed"],0)


class Checks(unittest.TestCase):
    def test_shared_startup_window(self):
        from datetime import datetime, timezone
        from quality_cost import bracket
        begin=datetime(2026,12,31,23,59,55,500000,tzinfo=timezone.utc)
        lines=[f"native {i} details" for i in range(-1,15)]
        lines+=["INFO 01-01 00:04:20 active","native 15 sample","INFO 01-01 00:04:29 idle"]
        self.assertEqual(bracket(lines,begin),[264,275])
        with self.assertRaises(AssertionError):
            bracket(lines[1:],begin)
        with self.assertRaises(ValueError):
            bracket(lines[:-1],begin)

    def setUp(self):
        self.original=make_panel()
        self.parts=[]
        for i,shards in enumerate(q.distribution(range(7),range(7),3).values()):
            take=[r for r in self.original["samples"] if r["shard"] in shards]
            p=copy.deepcopy(dict(self.original,samples=take[::-1],shards=shards))
            p["dispatch"]["pci_bus_id"]=i
            self.parts.append((p,shards))

    def test_cached_native_screen_uses_one_model_and_never_qualifies(self):
        from types import SimpleNamespace
        from pathlib import Path
        from moe_runs import commands
        a=SimpleNamespace(stage="screen",native_control=Path("previous"),workspace=Path("tmp"),
            gpu="device",panel=None,cases=Path("development"),reference=Path("reference"),
            prefix="new",ref_src=Path("source"),inputs=None,print_only=True,candidate="p_duet",tail=164)
        run,review=commands(a)
        self.assertEqual(run[-4:],["--limit","16","--audit-dev","natural"])
        self.assertNotIn("--panel",run)
        self.assertEqual(Path(review[2]).name,"dev_trend.py")
        self.assertEqual(review[review.index("--pair")+1],run[run.index("--out")+1])
        for a.stage in ("primary","independent","lock"):
            with self.assertRaises(ValueError):
                list(commands(a))
        a.stage="screen"
        a.panel=Path("holdout")
        with self.assertRaises(ValueError):
            list(commands(a))

    def test_leave_board_capacity(self):
        for n in range(3,9):
            use=q.distribution(range(n),range(n),3)
            self.assertLessEqual(len(use),min(n-2,3))
            self.assertEqual(sorted(sum(use.values(),[])),q.SHARDS)
            self.assertTrue(all(len(v)*64==384//len(use) for v in use.values()))
        self.assertEqual(list(q.distribution(range(7),[2,6],3)),[2,6])
        with self.assertRaises(RuntimeError):
            q.distribution([0,1,1],[0],1)
        with self.assertRaises(RuntimeError):
            q.distribution(range(7),[8],3)

    def test_frozen_development_subset(self):
        # Exactly the 16 IDs used by the existing screen, including the
        # non-sequential third question. Exercise a cached 384 or a 16 run.
        base=copy.deepcopy(self.original)
        for row,name in zip(base["samples"],
                            ["hotpot","squad","squad","squad","hotpot","squad","hotpot","hotpot",
                             "lookup","lookup","squad","hotpot","lookup","lookup","hotpot","squad"]):
            row["domain"]=name
            row["score"]=dict(correct=True,response_tokens=40,**(
                {"fields":1.} if name=="lookup" else {"token_f1":1.,"answer_sha":"f"*64}))
        rows=list(q.development(base).values())
        self.assertEqual(len(rows),16)
        self.assertEqual([x["index"] for x in rows[:3]],[0,1,8])
        old=copy.deepcopy(rows)
        new=copy.deepcopy(rows)
        old[0]["score"]["correct"]=new[2]["score"]["correct"]=False
        for i in (0,2):
            new[i]["output_hash"]="b"*64
        old=trend.keyed(old)
        score=trend.contrast(old,trend.keyed(new[::-1]))
        self.assertEqual([score[k] for k in ("n","hits","gained","lost","output_changed")],
                         [16,15,1,1,2])
        self.assertEqual(score["domains"]["hotpot"]["gained"],1)
        self.assertEqual(score["domains"]["lookup"]["lost"],1)
        self.assertNotIn("wall_s",str(score))
        with self.assertRaises(AssertionError):
            trend.keyed(new[:-1]+new[:1])
        new[0]["input_hash"]="a"*64
        with self.assertRaises(AssertionError):
            trend.contrast(old,trend.keyed(new))
        parts=[]
        for i in range(2):
            chosen=rows[i::2]
            self.assertEqual(q.Counter(r["domain"] for r in chosen),dict(hotpot=3,squad=3,lookup=2))
            parts.append((dict(base,dispatch=dict(base["dispatch"],pci_bus_id=i),
                               shards=[0],samples=chosen),[0]))
        for baseline in (base,dict(base,samples=rows)):
            report=q.merge(baseline,parts)
            self.assertEqual(report["split"],"development16")
            self.assertEqual(report["prompts"],16)
            self.assertFalse(report["independent"] or report["timing_eligible"])
            self.assertEqual(report["scores"]["lookup"]["pooled_hits"],4)
        with self.assertRaises(AssertionError):
            q.merge(base,self.parts,small=True)
        with self.assertRaises(AssertionError):
            q.merge(base,parts[::-1],small=True)
        with self.assertRaises(AssertionError):
            q.development(dict(base,samples=rows,independent=True))
        with self.assertRaises(AssertionError):
            q.development(dict(base,samples=rows[1:]+base["samples"][40:41]))

    def test_order_independent_and_no_inference_latency(self):
        report=q.merge(self.original,self.parts[::-1],small=False)
        self.assertFalse(report["timing_eligible"])
        self.assertEqual(report["prompts"],384)
        self.assertNotIn("wall_s",str(report))
        self.assertEqual(report["scores"]["hotpot"]["pooled_hits"],192)
        self.parts[0][0]["samples"][0]["output_hash"]="3"*64
        row=self.parts[0][0]["samples"][0]
        row["score"]["correct"]=False
        report=q.merge(self.original,self.parts,small=False)
        v=report["scores"][row["domain"]]
        self.assertEqual(v["output_changed"],1)
        self.assertEqual(v["pooled_hits"],v["reference_hits"]-1)

    def test_binding(self):
        for key,val in (("arm","p_duet+cross"),("case_set","new"),("independent",True),
                        ("graph_mode","EAGER"),("input_tokens",8192),("complete",False)):
            parts=copy.deepcopy(self.parts)
            parts[0][0][key]=val
            with self.subTest(key=key),self.assertRaises(AssertionError):
                q.merge(self.original,parts,small=False)
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts[1:],small=False)
        self.parts[1][0]["dispatch"]["pci_bus_id"]=0
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts,small=False)

    def test_wrong_subject_or_graph(self):
        row=self.parts[0][0]["samples"][0]
        row["audit"]["graph_replays"]=126
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts,small=False)
        row["audit"]["graph_replays"]=127
        row["input_hash"]="1"*64
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts,small=False)

    def test_lookup_and_qa_use_different_fields(self):
        r=self.parts[0][0]["samples"]
        self.assertEqual(r[0]["domain"],"lookup")
        self.assertNotIn("answer_sha",r[0]["score"])
        r[0]["score"]["fields"]=2.0
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts,small=False)
        r[0]["score"]["fields"]=1.
        del r[1]["score"]["answer_sha"]
        with self.assertRaises(AssertionError):
            q.merge(self.original,self.parts,small=False)


if __name__=="__main__":
    unittest.main()
