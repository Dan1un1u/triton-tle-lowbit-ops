"""CPU-only negative tests against disposable copies of real measurement records."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import stage35
import layerstat66
from proof_chain import audit
from witness_summary73 import inspect as check_witness

DATA = Path(__file__).resolve().parent / "evidence"


class RejectFaultyEvidence(unittest.TestCase):
    base = DATA / "replica44-paired.jsonl.gz"
    frozen = DATA / "replica44-paired-frozen.jsonl.gz"

    def setUp(self):
        if not __debug__:
            self.fail("Tests require assertions")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "copy.jsonl"
        self.lines = gzip.decompress(self.base.read_bytes()).splitlines()
        self.header = json.loads(self.lines[0])
        self.first = 1 + self.header["warmup"]

    def change(self, row, keys, value):
        buf = list(self.lines)
        obj = json.loads(buf[row])
        parent = obj
        for key in keys[:-1]:
            parent = parent[key]
        parent[keys[-1]] = value
        buf[row] = json.dumps(obj).encode()
        self.path.write_bytes(b"\n".join(buf) + b"\n")
        return self.path

    def test_control(self):
        meta, rows = stage35.validate(self.base, "stage")
        self.assertEqual((meta["active_fp8"],meta["active_fp16"]),(135,57))
        self.assertEqual(len(rows),384)
        self.assertEqual(stage35.validate(self.frozen, "stage")[0]["mode"], "frozen")

    def test_reject_settings(self):
        for keys,value in [
            (("forced_tokens",),128),
            (("profiler",), True),
            (("step_audit",), True),
            (("options","max_num_batched_tokens"),32768),
            (("options","enable_prefix_caching"),True),
            (("options","enforce_eager"),True),
            (("options","max_num_seqs"),2),
            (("options","model"),"/models/float"),
            (("dispatch","attention_impls"),{"FlashAttentionImpl":48}),
            (("dispatch","graph_classes"),[]),
            (("dispatch","pv","pytorch_l2"),.01),
        ]:
            with self.subTest(keys=keys), self.assertRaises(AssertionError):
                stage35.validate(self.change(0, keys, value),"stage")

    def test_reject_records(self):
        for keys,value in [
            (("worker","graph_replays"),126),
            (("worker","replaced"),True),
            (("worker","ingress","calls"),191),
            (("worker","pv","hashes",0),"0"*64),
            (("worker","pv","used","32768"),[]),
            (("worker","pv","calibrations"),44),
            (("worker","portable_coverage","prefill","attention_softmax"),191),
            (("worker","attention_calls","8192"),47),
            (("pair_position",),1),
            (("input_hash",),"f"*64),
            (("correct",),2),
            (("output_hash",), "incomplete"),
            (("token_f1",),1.5),
        ]:
            with self.subTest(keys=keys), self.assertRaises(AssertionError):
                stage35.validate(self.change(self.first, keys, value),"stage")
        with self.assertRaises(AssertionError):
            stage35.validate(self.change(-1, ("completed",), False), "stage")

    def test_reject_swapped_labels(self):
        with self.assertRaises(AssertionError):
            stage35.analyze({"frozen": self.base, "candidate": self.frozen}, reps=10)
        with self.assertRaises(AssertionError):
            stage35.analyze({"bf16": self.frozen, "candidate": self.base}, reps=10)
        with self.assertRaises(AssertionError):
            stage35.analyze({"budget": self.base, "frozen": self.frozen}, reps=10)

    def test_reject_unmatched_post_writer(self):
        # A digest of the same attention library cannot stand in for a
        # tensor identity check at the actual post-RoPE measurement boundary.
        def record(name):
            return json.loads((DATA/(name+".json")).read_bytes())
        ref=record("alltest44")
        alt=record("alltest64")
        post=record("post67")
        trial=record("layers68")
        assert layerstat66.inspect(trial,ref,alt,post,None)
        case=trial["cases"][-1]
        correct=case["digests"]["r44"]
        case["digests"]["r44"]=post["cases"][-1]["post"]["r44"]
        with self.assertRaises(AssertionError):
            layerstat66.inspect(trial,ref,alt,post,None)
        case["digests"]["r44"]=correct
        trial["post_encoder"]="0"*64
        with self.assertRaises(AssertionError):
            layerstat66.inspect(trial,ref,alt,post,None)
        del trial["post_encoder"]
        with self.assertRaises(AssertionError):
            layerstat66.inspect(trial,ref,alt,post,None)

    def test_reject_wrong_op_identity_and_coverage(self):
        src = DATA / "replica44-op.json"
        for field in ("gpu", "case"):
            v = json.loads(src.read_bytes())
            if field == "gpu":
                v["gpu"] = "6"
            else:
                v["measurements"][2] = v["measurements"][1]
            self.path.write_text(json.dumps(v))
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit(self.path, [self.base,self.frozen], DATA / "replica44-ir.json")

    def test_reject_wrong_layer_and_partial_heads(self):
        pack=DATA/"short73-cpu.json"
        def run():
            check_witness(DATA/"short73.jsonl.gz",self.path,DATA/"op61.json",DATA/"ir44.json")
        self.path.write_bytes(pack.read_bytes())
        run()
        wrong=json.loads(pack.read_bytes())
        wrong["layer"]=15
        self.path.write_text(json.dumps(wrong))
        with self.assertRaises(AssertionError):
            run()
        wrong=json.loads(pack.read_bytes())
        wrong["metrics"]["24576"]["candidate vs reference"]["heads"].pop()
        self.path.write_text(json.dumps(wrong))
        with self.assertRaises(AssertionError):
            run()

    def test_reject_duplicate_or_changed_bracket(self):
        from isolate82 import verify
        before,mid,after=(DATA/f"cold82-{name}.jsonl.gz" for name in ("start","current","finish"))
        inputs=(DATA/"primary44.json",DATA/"ir44.json",DATA/"stage44-previous.jsonl.gz")
        for paths in ([before,mid,before],[mid,before,after]):
            with self.subTest(paths=paths),self.assertRaises(AssertionError):
                verify(paths,*inputs)

    def test_geometry_does_not_count_pad_or_encoded_but_unused_pages(self):
        from geometry84 import analyze,page_groups
        z=analyze()
        self.assertEqual(z["totals"]["valid_pairs"],48*32*32768*32769//2)
        self.assertEqual(z["chunks"][0]["fp8_pairs"],0)
        for item in z["chunks"][1:]:
            n=item["context"]//64
            self.assertEqual(item["mixed_layer"]["used_low"],n-2)
            self.assertEqual(item["mixed_layer"]["prepared_low"],n-1)
            # Count keys independently by reducing to the start of each
            # 480-query group. Exclude the protected first history page.
            valid=sum((item["context"]-8192+q-q%480)//64*64-64 for q in range(8192))
            self.assertEqual(item["fp8_pairs"],valid*32*45)
        with self.assertRaises(AssertionError):
            page_groups(8192)

    def test_single_r51_reject_mixed_or_incomplete_log(self):
        # Validate the independent 768-question run without using timings
        # or accepting any records from interrupted three-configuration runs.
        path=DATA/"single83.jsonl.gz"
        self.lines=gzip.decompress(path.read_bytes()).splitlines()
        first=1+json.loads(self.lines[0])["warmup"]
        def check(src):
            return audit(DATA/"op83.json",[src],DATA/"ir44.json")
        self.assertTrue(check(path)["retrieval_r51_only"])
        for row,keys,value in (
            (0,("same_writer",),True),
            (0,("retrieval_slot",),2),
            (0,("dispatch","previous"),{}),
            (0,("dispatch","budget","calibrator"),"0"*64),
            (first,("pair_position",),1),
            (first,("worker","pv","budget_limit"),448),
            (first,("wall_s",),1.),
            (-1,("completed",),False),
        ):
            with self.subTest(row=row,keys=keys),self.assertRaises(AssertionError):
                check(self.change(row,keys,value))

    def test_reject_other_board_and_other_ir(self):
        with self.assertRaises(AssertionError):
            stage35.analyze({"frozen":self.frozen, "candidate":self.change(0,("gpu",),"88")},reps=10)
        with self.assertRaises(AssertionError):
            stage35.analyze({"frozen":self.frozen, "candidate":self.change(0,("triton",),"3.2.0")},reps=10)
        with self.assertRaises((AssertionError,KeyError)):
            audit(DATA / "replica44-op.json", [self.base,self.frozen], DATA / "ir44d.json")


class ProtectionBudget(unittest.TestCase):
    def test_two_readings_are_one_pair(self):
        from audit import read
        from isolate82 import summarize
        r30=read(DATA/"stage44-previous.jsonl.gz")[1]
        r44=read(DATA/"stage44.jsonl.gz")[1]
        # Duplicate control as a numerical unit test, never as hardware evidence.
        prior=json.loads((DATA/"stage44-summary.json").read_bytes())
        z=summarize(dict(before=r30,candidate=r44,after=r30),reps=64)
        self.assertEqual(z["n"],384)
        self.assertEqual(z["comparisons"]["after vs before"]["delta"]["mean"],[0.]*3)
        delta=z["diff_to_bracket"]["mean"]
        for i,v in enumerate(prior["comparisons"]["candidate vs previous"]["saved_ms"]["mean"]):
            self.assertAlmostEqual(delta[i],-v,places=7)

    def test_exact_fixed_budget(self):
        from risk81 import exact_control
        def sample(frozen, candidate):
            return {"scores":{"frozen":frozen,"candidate":candidate}}
        groups=[[sample(1,0),sample(1,1)], [sample(1,0),sample(0,1)]]
        # Four equally probable draws. Hit counts are 2,1,1,0.
        # Net changes are 2,0,1,-1.
        r=exact_control(groups,1)
        self.assertEqual(r["hits"],{"mean":1.,"central95":[0,2]})
        self.assertEqual(r["net"],{"mean":.5,"central95":[-1,2]})
        self.assertEqual(exact_control(groups,2)["net"],{"mean":1.,"central95":[1,1]})
        self.assertEqual(exact_control(groups,0)["net"],{"mean":0.,"central95":[0,0]})


if __name__=="__main__":
    unittest.main()
