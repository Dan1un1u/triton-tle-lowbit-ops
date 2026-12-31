"""Audited natural generation, without any token substitution or profiling."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

# Only the research binding can pass transformed V into the new library.
# In particular vLLM's startup/probe runs must never use it with the old ABI.
FP_ONLY = Path("/guard-proof.json").is_file() and not Path("/pv-proof.json").exists()
TESTED = FP_ONLY or Path("/pv-proof.json").is_file()
if FP_ONLY:
    assert "FLAGOS_S5000_HISTORY_LIBRARY" not in os.environ and Path("/ingress-proof.json").is_file()
elif TESTED:
    assert os.environ.pop("FLAGOS_S5000_HISTORY_LIBRARY", "/tested-history.so")=="/tested-history.so"

from backends.mthreads_s5000 import bench_32k as frozen
from qwen3_int8.bench_vllm_graph_32k import token_hash
from .cases import cases, grade


class NaturalWorker(frozen.GraphReplayWorker):
    def setup_natural_s5000(self,common=False,center_study=False,range_study=False,range_pair=False,adaptive=False,same_writer=False,watch=None,prefix_budget=False,step_audit=False,joint_scan=False):
        self.same_writer=same_writer
        info = self.install_replay_audit([0]*128)
        # Keep the handoff graph instrumentation and explicitly restore vLLM's sampler.
        self.model_runner._sample = self.fixed_decode.original
        if step_audit:
            from .decode_clock55 import GraphSteps
            self.step_audit=GraphSteps(self)
        self.binding = None
        self.ingress = None
        self.previous = None
        if TESTED:
            from research.s5000_pv.serving import Binding
            if common:
                from .one_forward import SharedBinding
                self.binding = SharedBinding()
                self.binding.center_study=center_study
                self.binding.range_study=range_study
            else:
                if watch is not None:
                    from .repeat49 import Watch
                    self.binding=Watch()
                    self.binding.layer=watch
                    self.binding.watching=False
                else:
                    self.binding = Binding()
                if range_pair:
                    self.binding.range_layers=(23,)
                if adaptive:
                    from .v_policy import WIDE
                    self.binding.range_layers=WIDE
                    self.binding.adaptive=True
            if joint_scan:
                from .sharing56 import Sharing
                from .serving import digest
                self.binding.joint=Sharing()
                proof=json.loads(Path("/budget-proof.json").read_bytes())
                assert proof["calibrator"]==digest(Path(__file__).with_name("prefix51.py"))
                assert proof["fp8"]==self.binding.hashes
                info["joint_budget"]=proof
            if prefix_budget:
                from .prefix51 import Budget
                from .serving import digest
                self.binding.budget_impl=Budget
                self.binding.range_layers=()
                proof=json.loads(Path("/budget-proof.json").read_bytes())
                assert proof["calibrator"]==digest(Path(__file__).with_name("prefix51.py"))
                assert proof["fp8"]==self.binding.hashes
                info["budget"]=proof
            info["pv"] = self.binding.cfg
            if Path("/ingress-proof.json").is_file():
                from .ingress_seal import PrefillWriter
                self.ingress=PrefillWriter()
                info["ingress"]=self.ingress.cfg
            if Path("/previous-pv-proof.json").is_file():
                assert adaptive and not common
                self.previous=Binding(previous=True)
                self.previous.range_layers=WIDE
                self.previous.adaptive=True
                info["previous"]=self.previous.cfg
                self.current=self.binding
        return info

    def arm_alert_s5000(self,index,key,control):
        from .alerts85 import Watch
        assert self.binding and not self.previous and not hasattr(self.binding,"joint")
        if not hasattr(self.binding,"alert"):
            self.binding.alert=Watch("/results/alerts85",control)
        assert self.binding.alert.control==control
        self.binding.alert.start(index,key)
        return True

    def watch_audit_input(self,index,layer):
        from .witness73 import Witness
        assert self.binding and not self.previous and not hasattr(self.binding,"joint")
        self.binding.joint=Witness(index,layer)
        self.audit_witness=True
        return True

    def install_twin61_s5000(self):
        from .twin61 import Twin
        assert self.previous and self.same_writer and self.ingress
        self.twin61=Twin()
        return True

    def begin_natural_s5000(self, mode, protect, record=(), watching=False):
        if watching:
            assert hasattr(self.binding, "watching")
            self.binding.watching=True
        assert self.model_runner._sample is self.fixed_decode.original
        self.begin_fixed_request()
        if hasattr(self,"step_audit"):
            self.step_audit.begin()
        rows={"q128":128,"q8192":8192}.get(mode)
        if rows:
            assert self.ingress and not self.previous
            mode="candidate"
        if self.ingress:
            self.ingress.begin("candidate" if mode=="previous" and self.same_writer else mode)
        if self.previous:
            from backends.mthreads_s5000 import portable_runtime as portable
            self.binding=self.previous if mode=="previous" else self.current
            portable.prefill_paged_attention=self.binding
            if mode=="previous":
                mode="candidate"
        if self.binding:
            self.binding.begin(mode,protect)
            if rows:
                from .query62 import QueryGuard
                self.query62=QueryGuard(self.binding,rows)
            if hasattr(self,"twin61"):
                assert mode=="candidate"
                other=self.previous if self.binding is self.current else self.current
                self.twin61.begin(self.binding,other,protect)
            if record:
                assert mode=="frozen"
                self.binding.record=set(record)
        else:
            assert mode=="frozen"

    def end_natural_s5000(self):
        report = self.finish_fixed_request()
        if hasattr(self,"step_audit"):
            report["step_times"]=self.step_audit.end()
        assert self.model_runner._sample is self.fixed_decode.original
        if self.binding:
            pv = self.binding.finish()
            if hasattr(self.binding,"alert"):
                report["alert85"]=self.binding.alert.finish()
            if getattr(self,"audit_witness",False):
                report["witness73"]=pv.pop("joint")
                del self.binding.joint,self.audit_witness
            report["pv"] = pv
            if hasattr(self,"query62"):
                report["query62"]=self.query62.finish()
                del self.query62
            if hasattr(self,"twin61"):
                report["twin61"]=self.twin61.finish()
        if self.ingress:
            report["ingress"]=self.ingress.end()
        return report


def check(worker, arm):
    assert worker["graph_replays"] == 127 and worker["replaced"] == 0 and worker["rank"] == 0
    if arm != "portable":
        assert "portable_coverage" not in worker
        return
    pre = worker["portable_coverage"]["prefill"]
    dec = worker["portable_coverage"]["decode_capture"]
    for key in ("qkv", "native_head_major_key_write", "attention_softmax", "kv_write",
                "o_proj", "gate_up", "swiglu", "down"):
        assert pre[key] == 192, (key, pre)
    assert pre["rmsnorm_int8"] == 384
    for key in ("decode_head_major_key", "fused_decode_down", "fused_decode_gate_swiglu"):
        assert dec[key] >= 48
    assert {int(k):v for k,v in worker["attention_calls"].items()} == {i*8192:48 for i in range(1,5)}
    root = Path(frozen.__file__).parent
    import hashlib
    expected = [hashlib.sha256((root / f"w8a8-prefill-{part}.so").read_bytes()).hexdigest()
                for part in ("history-cached-anchor", "tail-shared-boundary")]
    hashes = {int(k):v for k,v in worker["attention_sha256"].items()}
    pv = worker.get("pv",{})
    assert all(h==expected for h in hashes.values())
    if pv.get("active") and "fp_hashes" in pv:
        from .pv_accuracy import check_window, window
        if not pv["matched"] and window(pv["variant"]):
            return check_window(pv)
        fp={int(k):v for k,v in pv["fp_used"].items()}
        low={int(k):v for k,v in pv["used"].items()}
        for ctx in (8192,16384,24576,32768):
            assert sorted(fp.get(ctx,[])+low.get(ctx,[]))==list(range(48))
            assert not low.get(ctx) if ctx==8192 or pv["matched"] else fp.get(ctx,[])==pv["protected"]
        return
    assert hashes[8192]==expected
    for ctx in (16384,24576,32768):
        if pv.get("active"):
            assert len(pv["used"].get(ctx,pv["used"].get(str(ctx),[])))==48-len(pv["protected"])
        if not pv.get("active") or pv["protected"] or pv["scan"]:
            assert hashes[ctx]==expected


def main():
    from vllm import LLM, SamplingParams, __version__
    import torch
    import triton
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("bf16","portable","w8a8","vendor-w8a8"), required=True)
    for key in ("model", "tokenizer", "trajectory", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--repeat-probe", type=int, default=0,
                   help="Untimed interleaved replays of one development prompt after the normal run")
    p.add_argument("--watch-layer", type=int, default=16)
    p.add_argument("--count", type=int, default=384)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--step-audit",action="store_true",
                   help="Diagnostic only. Record MUSA events around each graph replay")
    p.add_argument("--repeat-input",action="store_true",
                   help="Diagnostic only. Repeat --first for all crossover trials")
    p.add_argument("--prefix-budget",action="store_true",
                   help="Test causal exponent allocation against the same R44 binaries")
    p.add_argument("--same-writer",action="store_true",help="Use the new fused writer on both sides of an isolated kernel comparison")
    p.add_argument("--crossover",choices=("pair","triple"),
                   help="Compare against the saved three-layer arm, optionally include matched FP16")
    p.add_argument("--extended44", action="store_true", help="Held-out 832-case study, not the 384 timing set")
    p.add_argument("--unseen32",action="store_true", help="Separate, preregistered 32 SQuAD + 96 retrieval requests")
    p.add_argument("--trajectory-only", action="store_true")
    p.add_argument("--paired",action="store_true",help="ABBA on repeated natural-generation prompts")
    p.add_argument("--three-way",action="store_true",help="Rotate frozen, matched FP16 and mixed-precision arms")
    p.add_argument("--frozen-pair",action="store_true",help="Within-process W8A8 control, alternating AB/BA over distinct prompts")
    p.add_argument("--matched-pair",action="store_true",help="Counterbalance candidate and matched FP16 within one process")
    p.add_argument("--matched-only",action="store_true",help="Isolate the FP16 schedule on the full set without enabling FP8 PV")
    p.add_argument("--adaptive",action="store_true",help="Layer-dependent FP8 V centering and headroom")
    p.add_argument("--range-pair",action="store_true",help="Layer 23 only, x16 V step versus FP16 protection")
    p.add_argument("--range-study",action="store_true",help="Replay FP8 V power-of-two range extensions")
    p.add_argument("--center-study",action="store_true",help="Untimed same-input FP8 V calibration ablations")
    p.add_argument("--common-layers",action="store_true",help="Replay FP16 and mixed layers on shared tensors before returning frozen outputs")
    p.add_argument("--retrieval57",choices=("recheck","fresh"),
                   help="Only diagnostic scores of the fixed, balanced table prompts")
    p.add_argument("--alert-scan",action="store_true",help="Untimed only. Save up to three original inputs on >=1% drift or invalid outputs")
    p.add_argument("--alert-control",action="store_true",help="Test capture at #212/L16/16K even without a violation")
    p.add_argument("--joint-scan",action="store_true",help="No timing. Compare R44, FP16 and R51 on the same QKV")
    p.add_argument("--audit-witness",type=int,nargs=2,metavar=("INDEX","LAYER"),
                   help="Capture one case in the untimed layer audit. Never use in speed runs.")
    p.add_argument("--witness-only",action="store_true",help="Debug one prompt without replaying its predecessors")
    p.add_argument("--layer-audit",action="store_true",help="Untimed comparisons on 48 fixed prompts. No task scores")
    p.add_argument("--audit-rest",action="store_true",help="Use the remaining 336 prompts in adaptive --layer-audit")
    p.add_argument("--paired-protect",type=int,nargs="+",help="Also evaluate stricter protection on each prompt in ABBA order")
    p.add_argument("--scan",action="store_true",help="untimed full-layer numerical check, retaining frozen hidden states")
    p.add_argument("--protect",type=int,nargs="*",default=[])
    p.add_argument("--dev-scan",type=int,default=0,help="Extra held-out calibration requests, after timed pairs")
    p.add_argument("--project-first-task",action="store_true",help="Use the selected task for an untimed frozen replay")
    p.add_argument("--record-projection",type=int,nargs="+",default=[],help="Separate untimed BF16 QKV fixture capture by layer")
    p.add_argument("--after-trace",action="store_true",help="One separate profiled request after the timed ones")
    p.add_argument("--twin61",action="store_true",help="Untimed per-layer bit comparison of FP8 buffering schedules")
    p.add_argument("--query62",action="store_true",help="Old retrieval only: float rescue of 128 vs 8192 final rows")
    p.add_argument("--budget-validation",action="store_true",help="Locked R51 vs R44 on the 832 tasks or the separate 768 retrieval prompts")
    p.add_argument("--retrieval-r51-only",action="store_true",
                   help="Run exactly the fixed 768 questions with one R51 engine. No other arms or timing.")
    args = p.parse_args()
    if FP_ONLY:
        assert args.arm=="portable" and args.matched_only and not args.protect
        assert not any((args.crossover,args.three_way,args.adaptive,args.layer_audit,args.prefix_budget,
                        args.paired,args.scan,args.common_layers,args.record_projection,args.matched_pair,
                        args.twin61,args.repeat_input,args.frozen_pair,args.after_trace))
    if args.retrieval_r51_only:
        assert TESTED and args.prefix_budget and args.retrieval57=="fresh" and args.count==768
        assert not any((args.same_writer,args.crossover,args.query62,args.budget_validation,
                        args.joint_scan,args.twin61,args.step_audit,args.repeat_input))
        assert not Path("/previous-pv-proof.json").exists()
    if args.alert_control:
        assert args.alert_scan and args.audit_rest
    if args.alert_scan:
        assert TESTED and args.layer_audit and args.adaptive and args.protect==[4,14,45]
        assert args.count==384 and Path("/ingress-proof.json").is_file()
        assert not any((args.joint_scan,args.audit_witness,args.crossover,args.prefix_budget,
                        args.record_projection,args.extended44,args.retrieval57,args.matched_only,
                        args.step_audit,args.paired_protect,args.trajectory_only,args.unseen32))
    if args.witness_only:
        assert args.audit_witness
    if args.audit_witness:
        assert TESTED and args.layer_audit and args.adaptive and args.protect==[4,14,45]
        assert 0<=args.audit_witness[1]<48 and args.audit_witness[1] not in args.protect
        assert not any((args.crossover,args.joint_scan,args.prefix_budget,args.repeat_input,
                        args.frozen_pair,args.retrieval57,args.step_audit,args.record_projection))
    if args.budget_validation:
        assert args.prefix_budget and args.same_writer and args.first==0 and args.warmup==6
        assert (args.retrieval57=="fresh" and args.crossover=="triple" and args.count==768 and not args.extended44) or (
            args.extended44 and not args.retrieval57 and args.crossover=="pair" and args.count==832)
        assert not any((args.layer_audit,args.query62,args.repeat_input,args.trajectory_only,args.repeat_probe,
                        args.twin61,args.frozen_pair,args.three_way,args.unseen32,args.step_audit))
    if args.query62:
        assert args.retrieval57=="recheck" and TESTED and not args.twin61
    if args.twin61:
        assert __debug__ and TESTED and args.same_writer and args.crossover=="pair"
        assert args.first==0 and args.count==384 and args.warmup==4
        assert not any((args.retrieval57,args.extended44,args.unseen32,args.prefix_budget,
                        args.repeat_input,args.trajectory_only,args.step_audit,args.frozen_pair))
    assert all(0<=x<48 for x in args.record_projection)
    if args.step_audit:
        assert 0<args.count<=96 and not args.extended44
        assert args.frozen_pair or (args.crossover=="triple" and args.first==0 and
                                   args.count==96 and args.warmup==6 and not any((
                                       args.repeat_input,args.prefix_budget,args.trajectory_only,
                                       args.retrieval57,args.record_projection,args.unseen32)))
    if args.retrieval57:
        from .retrieval57 import schedule
        assert args.first==0 and args.count==len(schedule(args.retrieval57)) and args.warmup==6
        assert args.adaptive and args.protect==[4,14,45] and Path("/ingress-proof.json").is_file()
        assert not any((args.layer_audit,args.trajectory_only,args.extended44,args.unseen32,
                        args.frozen_pair,args.repeat_input,args.paired_protect,
                        args.matched_pair,args.matched_only,args.scan,args.after_trace,args.dev_scan,
                        args.record_projection,args.paired,args.repeat_probe,args.three_way,args.common_layers))
        if not (args.budget_validation or args.retrieval_r51_only):
            assert not any((args.prefix_budget,args.crossover,args.same_writer))
    if args.joint_scan:
        assert args.layer_audit and args.adaptive and args.count==384 and args.protect==[4,14,45]
        assert not any((args.extended44,args.common_layers,args.paired_protect,args.crossover,args.prefix_budget))
        assert Path("/budget-proof.json").is_file() and Path("/ingress-proof.json").is_file()
    if (args.prefix_budget or args.repeat_input) and not (args.budget_validation or args.retrieval_r51_only):
        assert args.same_writer and args.crossover=="triple" and args.count%6==0
        assert not any((args.trajectory_only,args.extended44,args.unseen32,args.repeat_probe))
    if args.repeat_input:
        assert 0<=args.first<384 and not args.prefix_budget
    if args.prefix_budget:
        assert Path("/budget-proof.json").is_file() and args.first==0
    if args.project_first_task:
        assert args.record_projection and not args.trajectory_only and args.count==1 and TESTED
        assert not (args.scan or args.after_trace or args.paired or args.layer_audit)
    if args.paired or args.scan or args.dev_scan or args.after_trace or (args.record_projection and not args.project_first_task):
        assert args.trajectory_only and TESTED and 0<=args.dev_scan<=24
    if args.frozen_pair:
        assert TESTED and args.adaptive and args.protect==[4,14,45] and args.count%2==0
        assert Path("/ingress-proof.json").is_file() and Path("/guard-proof.json").is_file()
        assert not any((args.trajectory_only,args.paired,args.three_way,args.matched_only,args.matched_pair,
                        args.crossover,args.paired_protect,args.layer_audit,args.record_projection,
                        args.same_writer,args.after_trace,args.range_pair,args.dev_scan,args.scan))
    if args.same_writer:
        assert args.crossover and Path("/ingress-proof.json").is_file()
    if args.crossover:
        assert TESTED and Path("/previous-pv-proof.json").is_file()
        assert args.adaptive and args.protect==[4,14,45]
        assert not (args.after_trace or args.matched_pair or args.paired_protect or args.matched_only
                    or args.common_layers or args.record_projection or args.layer_audit or args.scan
                    or args.dev_scan or args.paired)
    if args.matched_pair:
        assert TESTED and args.protect and Path("/guard-proof.json").is_file()
        assert not (args.paired or args.scan or args.layer_audit or args.matched_only or
                    args.paired_protect or args.common_layers or args.record_projection or args.dev_scan)
    if args.matched_only:
        assert TESTED and Path("/guard-proof.json").is_file()
        assert not any((args.paired, args.scan, args.trajectory_only, args.after_trace, args.three_way))
    if args.three_way:
        assert args.paired and Path("/guard-proof.json").is_file()
        assert (args.count-int(args.scan))%6==0
    if args.adaptive:
        from .v_policy import BASE
        assert TESTED and Path("/guard-proof.json").is_file()
        assert not (args.common_layers or args.center_study or args.range_study or args.range_pair or
                    args.paired or args.matched_only or args.three_way)
        assert 45 in args.protect and set(args.protect)<set(BASE)
        assert not args.paired_protect or tuple(args.paired_protect)==BASE
        assert not args.layer_audit or not args.paired_protect
    if args.range_study:
        assert args.common_layers and not args.center_study
        assert args.protect==[i for i in range(48) if i not in (0,4,14,22,23,24,25,45)]
        args.center_study=True
    elif args.center_study:
        base=[0,4,14,22,23,24,25]
        assert args.common_layers and args.protect in (base,[i for i in range(48) if i not in base])
    if args.common_layers:
        assert not (args.paired_protect or args.paired or args.trajectory_only or args.matched_only)
        assert TESTED and args.protect and Path("/guard-proof.json").is_file()
        args.layer_audit=True
    if args.repeat_probe:
        assert TESTED and args.adaptive and args.count==1 and 0<=args.first<384
        assert 0<args.repeat_probe and args.repeat_probe%6==0
        assert args.protect==[4,14,45] and args.watch_layer not in args.protect and 0<=args.watch_layer<=20
        assert Path("/ingress-proof.json").is_file() and not Path("/previous-pv-proof.json").exists()
        assert not any((args.scan,args.dev_scan,args.after_trace,args.frozen_pair,args.matched_pair,args.crossover,
                        args.trajectory_only,args.record_projection,args.layer_audit,args.unseen32,args.extended44))
    if args.audit_rest:
        assert args.layer_audit and args.adaptive and not args.paired_protect
    if args.layer_audit:
        assert (args.paired_protect or args.common_layers or args.adaptive) and args.first==0
        if args.extended44:
            assert args.adaptive and args.count==832 and not (args.paired_protect or args.audit_rest)
        else:
            assert args.count==384
    if args.range_pair:
        assert args.paired_protect==[0,4,14,22,23,24,25,45]
        assert args.protect==[0,4,14,22,24,25,45] and not args.layer_audit
    if args.paired_protect:
        assert TESTED and Path("/guard-proof.json").is_file()
        assert not (args.trajectory_only or args.matched_only or args.paired or args.scan)
        assert set(args.protect)<set(args.paired_protect)
        assert args.paired_protect==sorted(set(args.paired_protect)) and all(0<=x<48 for x in args.paired_protect)
        assert len(args.paired_protect)<48
    if args.protect:
        assert TESTED and args.protect==sorted(set(args.protect))
    assert all(0<=x<48 for x in args.protect)
    assert frozen.official_image and args.warmup > 0
    assert (args.arm == "portable") == (frozen.shared_runtime is not None)
    assert (args.arm == "vendor-w8a8") == frozen.vendor_int8
    model_type = frozen.validate_model(args.model, "float" if args.arm=="bf16" else "int8")
    if args.arm != "bf16":
        assert model_type=="compressed-tensors"
    ids, _ = frozen.workload(args.trajectory)
    if args.unseen32 or args.extended44:
        assert not (args.unseen32 and args.extended44)
        assert not (args.trajectory_only or args.dev_scan or args.record_projection)
        assert not args.layer_audit or args.extended44
    if args.retrieval57:
        from .retrieval57 import prepare,details
        tok,rows=prepare(args.retrieval57)
    elif args.trajectory_only:
        tok = None
        rows = [["trajectory", ids]] * args.count
    else:
        tok, rows = cases(Path("/tasks"), args.first, 1 if args.repeat_input else args.count,args.unseen32,args.extended44)
        if args.repeat_input:
            assert len(rows)==1 and token_hash(rows[0][1])==Path(__file__).with_name("request_ids.txt").read_text().splitlines()[args.first]
            rows=rows*args.count
        if args.layer_audit and args.extended44:
            subset=list(range(832))
            assert len(rows)==len(subset)
        elif args.layer_audit:
            from .layer_audit import select_indices
            subset=select_indices([item[0] for item in rows])
            if args.adaptive:
                # Reserve a second, disjoint stratified group from each shard.
                idx=set(subset)
                remaining=[r[0] for i,r in enumerate(rows) if i not in idx]
                assert len(remaining)==336
                subset=sorted(i for s in range(6) for d,n in (("hotpot",4),("squad",2),("lookup",2))
                              for i in [x for x in range(64*s,64*s+64) if x not in idx and rows[x][0]==d][:n])
                assert len(set(subset))==48 and not idx.intersection(subset)
            if args.audit_rest:
                have=set(subset)
                subset=[i for i in range(384) if i not in have]
                assert len(subset)==336
            if args.alert_control:
                from .alerts85 import CONTROL
                assert CONTROL[0] in subset
                subset=[CONTROL[0]]
            if args.audit_witness:
                assert args.audit_witness[0] in subset
                if args.witness_only:
                    subset=[args.audit_witness[0]]
            rows=[rows[i] for i in subset]
    probes=[]
    if args.dev_scan:
        from transformers import AutoTokenizer
        from .lookup import example
        probe_tok=AutoTokenizer.from_pretrained("/models/float",local_files_only=True)
        start=248 if args.adaptive else 224
        probes=[example(probe_tok, i)[0] for i in range(start,start+args.dev_scan)]
    options = dict(model=str(args.model), tokenizer=str(args.tokenizer), tensor_parallel_size=1,
                   dtype="bfloat16", enforce_eager=False, max_model_len=32896,
                   max_num_batched_tokens=8192, max_num_seqs=1, block_size=64,
                   enable_chunked_prefill=True, enable_prefix_caching=False,
                   gpu_memory_utilization=.95, num_gpu_blocks_override=515, disable_log_stats=False,
                   async_scheduling=True,
                   compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1]),
                   attention_config=dict(backend="TRITON_ATTN" if args.arm=="portable" else "FLASH_ATTN"),
                   worker_extension_cls="research.s5000_pv.natural.NaturalWorker")
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    assert config.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
    assert config.scheduler_config.async_scheduling and config.cache_config.num_gpu_blocks == 515
    dispatch, = engine.collective_rpc("setup_natural_s5000", timeout=60,args=(args.common_layers,args.center_study,args.range_study,args.range_pair,args.adaptive,args.same_writer,args.watch_layer if args.repeat_probe else None,args.prefix_budget,args.step_audit,args.joint_scan))
    if args.arm == "bf16":
        assert dispatch["attention_impls"].get("FlashAttentionImpl") == 48
    else:
        for field in ("quant_methods", "linear_schemes"):
            assert any("W8A8Int8" in name for name in dispatch[field]), dispatch
    sampler = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
    head = dict(options=options, arm=args.arm, gpu=os.environ["MTHREADS_VISIBLE_DEVICES"],
                first=args.first, count=args.count, warmup=args.warmup, forced_tokens=0, profiler=False,
                paired=args.paired, scan=args.scan, protected=args.protect, three_way=args.three_way,
                dispatch=dispatch, vllm=__version__, torch=torch.__version__, triton=triton.__version__)
    if args.arm=="vendor-w8a8" and hasattr(frozen.vendor_int8_runtime,"REGISTRATION"):
        import hashlib
        shim=frozen.vendor_int8_runtime
        assert not TESTED and not frozen.shared_runtime and triton.__version__=="3.6.0"
        assert dispatch["linear_kernels"]=={"TritonInt8ScaledMMLinearKernel":96}
        assert dispatch["linear_schemes"]=={"CompressedTensorsW8A8Int8":96}
        assert dispatch["quant_methods"]["CompressedTensorsW8A8Int8MoEMethod"]==48
        assert dispatch["attention_impls"]=={"FlashAttentionImpl":48}
        head["int8_compatibility"]=dict(registration=shim.REGISTRATION,native=False,
            adapter_sha256=hashlib.sha256(Path(shim.__file__).read_bytes()).hexdigest())
    if args.twin61:
        enabled,=engine.collective_rpc("install_twin61_s5000",timeout=60)
        assert enabled
        head["twin61"]=True
    if args.retrieval57:
        head["retrieval57"]=args.retrieval57
        if args.query62:
            head["query62"]=True
    if args.extended44:
        head["extended44"]=True
    if args.unseen32:
        head["unseen32"]=True
    if args.audit_witness:
        head["audit_witness"]=args.audit_witness
        head["witness_only"]=args.witness_only
    if args.alert_scan:
        head.update(alert_scan=True,alert_control=args.alert_control)
    if args.layer_audit:
        head.update(layer_audit=True,count=len(rows),indices=subset,common_layers=args.common_layers)
    if args.center_study:
        head["center_study"]=True
        if args.range_study:
            head["range_study"]=True
    if args.step_audit:
        head["step_audit"]=True
    if args.repeat_input:
        head["repeat_input"]=args.first
    if args.joint_scan:
        head["joint56"]=True
    if args.prefix_budget:
        head["budget51"]=True
        if args.budget_validation:
            head["budget_validation"]=True
        if args.retrieval_r51_only:
            assert "previous" not in dispatch
            head["retrieval_r51_only"]=True
        else:
            assert dispatch["previous"]["builds"]==dispatch["pv"]["builds"]
            assert dispatch["previous"]["guard"]["builds"]==dispatch["pv"]["guard"]["builds"]
    if args.same_writer:
        head["same_writer"]=True
    if args.range_pair:
        head["range_pair"]=True
    if args.matched_pair:
        head["matched_pair"]=True
    if args.adaptive:
        head["adaptive"]=True
    if args.matched_only:
        head["matched_only"] = True
    if FP_ONLY:
        head["fp16_only"] = True
    print("FLAGOS_S5000_DISPATCH", json.dumps(head), flush=True)
    with ExitStack() as stack:
        masks=[args.protect]
        outputs=[args.output.with_suffix(".jsonl")]
        if args.retrieval57 and not args.retrieval_r51_only:
            masks.extend([args.protect,args.protect])
            suffixes=("candidate","q8192") if args.query62 else ("frozen","matched")
            if args.budget_validation:
                suffixes=("previous","frozen")
            outputs.extend([args.output.parent/f"{k}.jsonl" for k in suffixes])
        elif args.crossover:
            masks.append(args.protect)
            outputs.append(args.output.parent/"previous.jsonl")
            if args.crossover=="triple":
                masks.append(args.protect)
                outputs.append(args.output.parent/"matched.jsonl")
        if args.frozen_pair:
            masks.append(args.protect)
            outputs.append(args.output.parent/"frozen.jsonl")
        if args.matched_pair:
            masks.append(args.protect)
            outputs.append(args.output.parent/"matched.jsonl")
        if args.paired_protect:
            masks.append(args.paired_protect)
            outputs.append(args.output.parent/"guarded.jsonl")
        streams=[stack.enter_context(path.open("x")) for path in outputs]
        def write(item,slot=0):
            print(json.dumps(item,allow_nan=False,separators=(",",":")),file=streams[slot],flush=True)
        for slot,mask in enumerate(masks):
            hdr=dict(head,protected=mask)
            if args.retrieval57:
                hdr.update(retrieval_slot=slot)
            elif args.crossover:
                hdr.update(crossover=args.crossover,crossover_slot=slot)
            elif len(masks)==2:
                if args.frozen_pair:
                    hdr.update(frozen_slot=slot)
                elif args.matched_pair:
                    hdr.update(matched_slot=slot)
                else:
                    hdr.update(guard_pair=True,guard_slot=slot)
            write(hdr,slot)
        # Reset at each request and keep a full 32K prompt even on the second arm.
        def positions(i):
            if len(masks)==3:
                # All six orders. Each arm appears twice in each position and
                # follows each of the other arms equally often per six prompts.
                return ((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1))[i%6]
            return range(len(masks)) if i%2==0 else reversed(range(len(masks)))
        order=((i,j,p) for i in range(-args.warmup,len(rows)) for p,j in enumerate(positions(i)))
        for idx,slot,position in order:
            item = rows[idx] if idx>=0 else ["warmup", ids]
            mode="candidate" if TESTED else "frozen"
            if args.retrieval57:
                modes=("q128","candidate","q8192") if args.query62 else ("candidate","frozen","matched")
                if args.budget_validation:
                    modes=("candidate","previous","frozen")
                mode=modes[slot]
            elif args.crossover:
                mode=("candidate","previous","matched")[slot]
            if args.matched_only or (args.matched_pair and slot==1):
                mode="matched"
            if (args.frozen_pair and slot==1) or (args.paired and idx%4 in (0,3)):
                mode="frozen"
            if args.three_way:
                seq=("frozen","matched","candidate","candidate","matched","frozen")
                mode=seq[(idx-int(args.scan))%6] if idx>=0 else ("frozen","matched","candidate")[idx%3]
            if args.layer_audit or (args.scan and idx==0):
                mode="compare"
            if args.alert_scan and idx>=0:
                ready,=engine.collective_rpc("arm_alert_s5000",timeout=60,
                    args=(subset[idx],token_hash(item[1]),args.alert_control))
                assert ready
            if args.audit_witness and idx>=0 and subset[idx]==args.audit_witness[0]:
                ready,=engine.collective_rpc("watch_audit_input",timeout=60,args=tuple(args.audit_witness))
                assert ready
            engine.collective_rpc("begin_natural_s5000", timeout=60,args=(mode,masks[slot]))
            t = time.monotonic()
            response, = engine.generate([{"prompt_token_ids":item[1]}], sampler, use_tqdm=False)
            wall = time.monotonic()-t
            audit, = engine.collective_rpc("end_natural_s5000", timeout=60)
            check(audit, args.arm)
            if TESTED:
                assert audit["pv"]["active"]==(mode!="frozen")
                contract=dispatch["previous" if mode=="previous" else "pv"]
                assert audit["pv"]["variant"] == contract["variant"]
                assert audit["pv"]["hashes"]==[b["candidate.so"] for b in contract["builds"]]
                if "ingress" in dispatch:
                    used=mode not in ("previous","frozen") or (mode=="previous" and args.same_writer)
                    assert audit["ingress"]["calls"]==(192 if used else 0)
                    assert audit["ingress"]["sha256"]==dispatch["ingress"]["writer" if used else "original"]
                if "guard" in contract:
                    assert audit["pv"]["matched"]==(mode=="matched")
                    assert audit["pv"]["fp_hashes"]==[b["candidate.so"] for b in contract["guard"]["builds"]]
            assert response.finished and not response.num_cached_tokens and response.prompt_token_ids == item[1]
            result, = response.outputs
            gen = list(result.token_ids)
            assert len(gen)==128 and len(item[1])==32768
            m = response.metrics
            assert m and not m.is_corrupted and m.scheduled_ts > 0
            pf, de = m.first_token_ts-m.scheduled_ts, m.last_token_ts-m.first_token_ts
            assert min(pf, de, wall)>0
            score = grade(tok, item, gen) if tok and idx>=0 and not args.layer_audit else {}
            sample = dict(mode=mode,index=args.first+idx if idx>=0 else idx, domain=item[0], prefill_s=pf, decode_s=de,
                          wall_s=wall, tpot_ms=1000*de/127, input_hash=token_hash(item[1]),
                          output_hash=token_hash(gen), worker=audit, **score)
            if args.twin61 or args.retrieval57:
                for key in ("wall_s","tpot_ms","prefill_s","decode_s"):
                    del sample[key]
                if args.retrieval57 and idx>=0:
                    sample["retrieval"]=details(tok,item,gen)
            if args.repeat_input and idx>=0:
                sample.update(index=idx,repeated_index=args.first)
            if args.layer_audit:
                sample["index"]=subset[idx] if idx>=0 else idx
                # Deliberately withhold times from instrumented comparisons.
                for k in ("wall_s","tpot_ms","prefill_s","decode_s"):
                    del sample[k]
            if len(masks)>1:
                sample["pair_position"]=position
            write(sample,slot)
            if args.twin61:
                print("twin61",idx,slot,sum(map(sum,audit["twin61"]["changes"].values())),flush=True)
            elif args.layer_audit:
                print("layer_audit",idx,slot,flush=True)
            else:
                print("sample", idx, "guarded" if slot and args.paired_protect else mode, pf, de, wall, flush=True)
        if probes:
            with (args.output.parent/"scan.jsonl").open("x") as log:
                for seq in probes:
                    engine.collective_rpc("begin_natural_s5000",timeout=60,args=("compare",args.protect))
                    response,=engine.generate([{"prompt_token_ids":seq}], sampler,use_tqdm=False)
                    audit,=engine.collective_rpc("end_natural_s5000",timeout=60)
                    check(audit,args.arm)
                    assert response.finished and not response.num_cached_tokens
                    assert len(response.outputs[0].token_ids)==128
                    row=dict(input_hash=token_hash(seq),pv=audit["pv"])
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)
                    print("scan",row["input_hash"][:12],flush=True)
        if args.repeat_probe:
            from .repeat49 import investigate
            investigate(engine,sampler,args,rows[0],head,check,token_hash)
        if args.record_projection:
            if args.project_first_task:
                ids=rows[0][1]
                assert token_hash(ids)==Path(__file__).with_name("request_ids.txt").read_text().splitlines()[args.first]
            engine.collective_rpc("begin_natural_s5000",timeout=60,args=("frozen",args.protect,args.record_projection))
            response,=engine.generate([{"prompt_token_ids":ids}],sampler,use_tqdm=False)
            audit,=engine.collective_rpc("end_natural_s5000",timeout=60)
            check(audit,args.arm)
            assert response.finished and not response.num_cached_tokens and len(response.outputs[0].token_ids)==128
            d=dict(input_hash=token_hash(ids),output_hash=token_hash(list(response.outputs[0].token_ids)),worker=audit)
            with (args.output.parent/"projection-audit.json").open("x") as f:
                json.dump(d,f,indent=2,allow_nan=False)
            print("captured",len(audit["pv"]["samples"]),flush=True)
        if args.after_trace:
            for mode in (("candidate","matched") if args.matched_pair else ("candidate",)):
                folder=args.output.parent if mode=="candidate" else args.output.parent/"matched"
                folder.mkdir(exist_ok=True)
                dest=str(folder/"pv-trace.json")
                engine.collective_rpc("begin_natural_s5000",timeout=60,args=(mode,args.protect))
                engine.collective_rpc("start_request_trace",timeout=60)
                response,=engine.generate([{"prompt_token_ids":ids}],sampler,use_tqdm=False)
                audit,=engine.collective_rpc("end_natural_s5000",timeout=60)
                engine.collective_rpc("export_request_trace",timeout=180,args=(dest,))
                check(audit,args.arm)
                assert response.finished and not response.num_cached_tokens and len(response.outputs[0].token_ids)==128
                (folder/"trace-audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False))
        for slot in range(len(masks)):
            write(dict(completed=True,count=len(rows)),slot)
        print("FLAGOS_S5000_RESULT", len(rows), flush=True)


if __name__ == "__main__":
    main()
