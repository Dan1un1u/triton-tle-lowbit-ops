"""CPU checks. No activation or checkpoint fixtures on the reviewing machine."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest

from alerts85 import Watch, classify, CONTROL, LIMIT

HERE=Path(__file__).resolve().parent


class TriggerTests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(classify(1,10000),("drift",.01))
        self.assertEqual(classify(0,4),("ok",0.0))
        self.assertEqual(classify(.999,10000)[0],"ok")
        for z in (math.nan,math.inf,-math.inf):
            self.assertEqual(classify(z,1),("nonfinite",None))
            self.assertEqual(classify(1,z),("nonfinite",None))
        for e,n in ((-1,1),(1,0),(0,0)):
            self.assertEqual(classify(e,n),("invalid-energy",None))

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ids=(HERE/"request_ids.txt").read_text().splitlines()
        self.watch=Watch(Path(tmp.name)/"private",False)
        self.calls=[]
        self.watch._capture=lambda path,*a:self.calls.append(path.name)

    def check(self,l,ctx,err2,norm2):
        active=ctx>8192 and l not in (4,14,45)
        self.watch.inspect(SimpleNamespace(scan=True,adaptive=True),l,(ctx,1),None,None,
                           SimpleNamespace(tolist=lambda:[err2,norm2]),active)

    def scan(self,index,events):
        self.watch.start(index,self.ids[index])
        for ctx in (8192,16384,24576,32768):
            for l in range(48):
                self.check(l,ctx,events.get((l,ctx),0),10000)
        return self.watch.finish()

    def test_cap_per_engine_including_protected_path(self):
        self.assertFalse(self.scan(0,{})["events"])
        x=self.scan(1,{(4,8192):1,(16,16384):1})
        y=self.scan(2,{(45,24576):1,(0,32768):1})
        self.assertEqual(len(self.calls),LIMIT)
        self.assertEqual([e["fp8"] for e in x["events"]],[False,True])
        self.assertEqual([e["saved"] for e in y["events"]],[True,False])

    def test_invalid_still_saved_before_abort(self):
        self.watch.start(0,self.ids[0])
        with self.assertRaises(FloatingPointError):
            self.check(0,8192,math.nan,5)
        self.assertEqual(self.calls,["0-0-8192"])

    def test_control_does_not_invent_an_alarm(self):
        self.watch.control=True
        row=self.scan(CONTROL[0],{})
        event,=row["events"]
        self.assertEqual(row["checked"],192)
        self.assertEqual(event["reason"],"ok")
        self.assertTrue(event["control"])
        self.assertEqual(event["folder"],"-".join(map(str,CONTROL)))

    def test_wrong_request_and_duplicate_layer_rejected(self):
        with self.assertRaises(AssertionError):
            self.watch.start(1,self.ids[0])
        self.watch.start(1,self.ids[1])
        self.check(1,8192,0,1)
        with self.assertRaises(AssertionError):
            self.check(1,8192,0,1)
        with self.assertRaises(AssertionError):
            self.watch.finish()


class EvidenceTests(unittest.TestCase):
    data=HERE/"evidence"

    def load(self,name):
        return json.loads((self.data/(name+".json")).read_bytes())

    def test_control_capture_matches_operator_and_cpu(self):
        from alert_check85 import verify
        log=self.data/"guard85-alerts-control.jsonl.gz"
        summary=verify(log,self.load("replica44-op"),self.load("replica44-ir"),"alerts-control")
        self.assertEqual(summary,self.load("guard85-verified-alerts-control"))
        self.assertEqual((summary["n"],summary["summary"]["n"],summary["saved"]),(1,192,1))
        event,=summary["alerts"]
        cpu,=self.load("guard85-cpu")
        self.assertEqual(cpu["candidate"],summary["identity"]["fp8"])
        self.assertEqual(cpu["guard"],summary["identity"]["fp16"])
        self.assertEqual(cpu["board"],summary["gpu"])
        self.assertEqual(cpu["input_hash"],(HERE/"request_ids.txt").read_text().splitlines()[212])
        self.assertEqual(cpu["elements"],33554432)
        self.assertTrue(cpu["cpu_reference_ok"] and not cpu["nonfinite"])
        self.assertTrue(0<=cpu["reference_l2"]<.01)
        self.assertTrue(math.isclose(cpu["recomputed_drift"],event["l2"],rel_tol=5e-5))
        for k in ("control","index","context","layer","fp8","reason","l2","saved"):
            self.assertEqual(event[k],cpu[k])
        self.assertTrue(event["control"])
        self.assertEqual(event["reason"],"ok")
        self.assertEqual(set(cpu["inputs"]),{"q","k","v","q_scale","k_scale","v_scale","table",
                                             "lengths","offsets","page_ids"})
        self.assertEqual(set(cpu["outputs"]),{"candidate","frozen","meta"})

    def test_untimed_scan_covers_384_full_requests(self):
        from close85 import as_json, audit, same
        from alert_check85 import verify
        paths=[]
        for k in ("first","rest"):
            name="alerts-"+k
            path=self.data/("guard85-"+name+".jsonl.gz")
            result=verify(path,self.load("replica44-op"),self.load("replica44-ir"),name)
            same(as_json(result),self.load("guard85-verified-"+name))
            paths.append(path)
        check=self.load("guard85-verified-alerts")
        check["logs"]={"guard85-"+k:v for k,v in check["logs"].items()}
        result=audit(self.data/"replica44-op.json",paths,self.data/"replica44-ir.json",True)
        same(as_json(result),check)
        self.assertEqual((result["n"],result["summary"]["all"]["n"]),(384,73728))
        with self.assertRaises(AssertionError):
            audit(self.data/"replica44-op.json",paths[:1]*2,self.data/"replica44-ir.json",True)

    def test_cannot_rebrand_a_control_as_an_anomaly(self):
        from alert_check85 import verify
        src=self.data/"guard85-alerts-control.jsonl.gz"
        lines=gzip.decompress(src.read_bytes()).splitlines()
        row=json.loads(lines[-2])
        row["worker"]["alert85"]["events"][0]["reason"]="drift"
        lines[-2]=json.dumps(row).encode()
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/"temp.jsonl"
            log.write_bytes(b"\n".join(lines))
            with self.assertRaises(AssertionError):
                verify(log,self.load("replica44-op"),self.load("replica44-ir"),"alerts-control")

    def test_fp16_recovery_has_no_fp8_mount_or_invocation(self):
        from close85 import BUNDLE,instance,load
        from proof_chain import audit
        d=BUNDLE
        op=load(d/"op.json")
        inst=instance(d,"escape",op["gpu"])
        self.assertIn("/guard-h.so",inst["readonly"])
        self.assertNotIn("/tested-history.so",inst["readonly"])
        proof=audit(d/"op.json",[d/"escape85.jsonl.gz"],d/"ir.json")
        self.assertEqual(proof,load(d/"escape85-verified.json"))
        self.assertEqual(proof["modes"],["matched"])
        self.assertFalse(proof["identity"]["fp8"])
        self.assertEqual(len(proof["identity"]["fp16"]),2)

    def test_detect_a_single_accidental_fp8_call_in_warmup_or_test(self):
        from close85 import BUNDLE as d
        from proof_chain import audit
        for i in (1,2):
            lines=gzip.decompress((d/"escape85.jsonl.gz").read_bytes()).splitlines()
            row=json.loads(lines[i])
            row["worker"]["pv"]["used"]={"32768":[10]}
            lines[i]=json.dumps(row).encode()
            with TemporaryDirectory() as tmp:
                log=Path(tmp)/"temp.jsonl"
                log.write_bytes(b"\n".join(lines))
                with self.assertRaises(AssertionError):
                    audit(d/"op.json",[log],d/"ir.json")

    def test_reject_frozen_kernel_as_compatible_vendor_kernel(self):
        from quality85 import check_compat
        with self.assertRaises(AssertionError):
            check_compat(self.data/"solo77-frozen.jsonl.gz")

    def test_writer_checks_match_the_deployed_library(self):
        from close85 import BUNDLE as d, writer_proof, read
        header=read(d/"escape85.jsonl.gz")[0]
        dispatch=header["dispatch"]
        self.assertEqual(len(writer_proof(d,dispatch,header["gpu"])),3)
        dispatch["ingress"]["evidence"].reverse()
        with self.assertRaises(AssertionError):
            writer_proof(d,dispatch,header["gpu"])

    def test_independent_roles_and_card_must_match_the_file(self):
        from close85 import engine
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            old=self.data/"solo77-bf16.jsonl.gz"
            target=base/"bf16.jsonl.gz"
            target.write_bytes(old.read_bytes())
            self.assertEqual(engine(base,"bf16","bf16","3")["graph_replays"],384*127)
            with self.assertRaises(AssertionError):
                engine(base,"bf16","bf16","1")
            (base/"frozen.jsonl.gz").write_bytes(old.read_bytes())
            with self.assertRaises(AssertionError):
                engine(base,"frozen","frozen","3")
            # Even a silent change in the cache budget must invalidate the run.
            lines=gzip.decompress(old.read_bytes()).splitlines()
            header=json.loads(lines[0])
            header["options"]["num_gpu_blocks_override"]+=1
            lines[0]=json.dumps(header).encode()
            target.write_bytes(gzip.compress(b"\n".join(lines)))
            with self.assertRaises(AssertionError):
                engine(base,"bf16","bf16","3")

    def test_separate_engines_and_smoke_are_not_interchangeable(self):
        from close85 import BUNDLE as d, instance, load
        from proof_chain import audit
        from stage35 import validate
        op=load(d/"op.json")
        meta=instance(d,"smoke",op["gpu"])
        proof=audit(d/"op.json",[d/f"smoke{s}.jsonl.gz" for s in ("","-previous","-matched")],d/"ir.json")
        self.assertEqual(proof,load(d/"verified-smoke.json"))
        self.assertEqual(sorted(proof["orders"].values()),[1]*6)
        for p in (d/"smoke.jsonl.gz",self.data/"guard85-alerts-control.jsonl.gz"):
            with self.assertRaises(AssertionError):
                validate(p,"stage")
        with TemporaryDirectory() as tmp:
            # A hidden FP8 mount makes this invalid even with zero invocations.
            other=load(d/"instance-escape.json")
            other["readonly"].append("/tested-history.so")
            path=Path(tmp)/"instance-escape.json"
            path.write_text(json.dumps(other))
            with self.assertRaises(AssertionError):
                instance(path.parent,"escape",meta["board"])

    def test_moving_tag_has_distinct_unscored_failures(self):
        from close85 import vendor_checks
        from published85 import classify, MISSING
        from native85 import REJECT
        self.assertEqual(len(vendor_checks()),3)
        self.assertEqual(classify(MISSING,1),("blocked-at-import",MISSING))
        self.assertEqual(classify(REJECT,1),("rejected-at-config",REJECT))
        self.assertEqual(classify("PROBE85_READY",0),("loaded-needs-full-evaluation",None))
        with self.assertRaises(RuntimeError):
            classify("unknown library error",1)

    def test_unfinished_attempt_does_not_supply_a_single_score(self):
        from close85 import interrupted_attempt, BUNDLE
        fault=interrupted_attempt()
        self.assertEqual(fault["measurement_rows_included"],0)
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in ("recovery.json","instance-frozen.json"):
                (d/name).write_bytes((BUNDLE/name).read_bytes())
            fault["measurement_rows_included"]=1
            (d/"interrupted.json").write_text(json.dumps(fault))
            with self.assertRaises(AssertionError):
                interrupted_attempt(d)

    def test_diagnostic_result_cannot_be_mixed_into_formal_performance(self):
        from close85 import BUNDLE, load, diagnostics, same
        from stage35 import validate
        result=diagnostics()
        same(result,load(BUNDLE/"diagnostics.json"))
        self.assertFalse(result["quality"]["native"])
        self.assertTrue(result["quality"]["quality_only"])
        self.assertEqual(result["quality"]["n"],384)
        with self.assertRaises(AssertionError):
            validate(self.data/"compat85.jsonl.gz","stage")

    def test_no_vendor_scores_on_failure(self):
        from native85 import LOCK, OPTIONS, REJECT, inspect_failure
        result=self.load("native85")
        lock=json.loads(LOCK.read_bytes())
        self.assertEqual(result["status"],"rejected-at-config")
        self.assertEqual(result["requested"],OPTIONS)
        self.assertEqual(result["image"],lock["image"])
        self.assertEqual(result["checkpoint"],lock["checkpoints"]["int8"])
        self.assertEqual(result["versions"],["0.28.0","2.11.0.post2+musa5.2.0","3.2.0"])
        self.assertEqual(result["probe_sha256"],hashlib.sha256((HERE/"native85.py").read_bytes()).hexdigest())
        self.assertEqual(result["error"],REJECT)
        self.assertEqual(result["completed_requests"],0)
        self.assertNotIn("quality",result)
        self.assertEqual(inspect_failure(result["error"],result["exit"]),result["status"])
        self.assertEqual(inspect_failure("PROBE85_READY",0),"loaded-needs-full-evaluation")
        with self.assertRaises(RuntimeError):
            inspect_failure("out of memory",1)


if __name__=="__main__":
    unittest.main()
