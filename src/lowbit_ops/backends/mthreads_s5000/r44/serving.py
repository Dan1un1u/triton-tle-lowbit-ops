"""Opt-in vLLM adapter. Keep the frozen launcher and Decode path immutable."""
import json
from pathlib import Path
import hashlib
import torch

from backends.mthreads_s5000 import native_prefill_experiment as native
from backends.mthreads_s5000 import portable_runtime as portable
from .runtime import Workspace, entries
from .pv_accuracy import EARLY, GUARDS, check_window, window


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


class Binding:
    """One request, four sequential chunks, one rank. No prefix cache."""
    def __init__(self, previous=False):
        prefix="/previous-" if previous else "/"
        self.guard=Path(prefix+"guard-proof.json").is_file()
        self.fp_only = not Path(prefix+"pv-proof.json").is_file()
        if self.fp_only:
            # Recovery must still work when FP8 libraries are absent or untrusted.
            assert self.guard and not previous
            assert not any(Path(p).exists() for p in ("/tested-history.so","/pv-tail.so"))
            cfg = dict(variant="fp16-only", builds=[])
            self.hashes = []
        else:
            cfg = json.loads(Path(prefix+"pv-proof.json").read_text())
            self.history = prefix+"tested-history.so"
            self.tail = prefix+"pv-tail.so"
            self.libs, _ = entries(self.history,self.tail)
            self.hashes = [digest(lib._name) for lib,_ in self.libs]
            assert self.hashes == [m["candidate.so"] for m in cfg["builds"]]
            assert cfg["runtime"]==digest(Path(__file__).with_name("runtime.py"))
        self.name = cfg["variant"]
        self.cfg = cfg
        if self.guard:
            from .float_path import FloatWorkspace
            proof=json.loads(Path(prefix+"guard-proof.json").read_text())
            self.guard_paths=(prefix+"guard-h.so",prefix+"guard-t.so")
            self.fplib,_=entries(*self.guard_paths)
            self.fp_hashes=[digest(lib._name) for lib,_ in self.fplib]
            assert self.fp_hashes==[m["candidate.so"] for m in proof["builds"]]
            assert proof["path"]==digest(Path(__file__).with_name("float_path.py"))
            self.cfg["guard"]=proof
            self.fp_ws=FloatWorkspace
        assert native.history_candidate is None
        if not previous:
            assert portable.prefill_paged_attention is native.prefill_paged_attention
            portable.prefill_paged_attention = self
        self.active = False

    def begin(self, mode, protect):
        assert mode in ("frozen","candidate","compare","matched")
        if self.fp_only:
            assert mode == "matched" and not protect
        self.active = mode != "frozen"
        self.matched=mode=="matched"
        if self.matched:
            assert self.guard
        self.fp_used={}
        self.record=set()
        self.samples=[]
        self.fp_scan={}
        self.fp_data={}
        self.scan = mode=="compare"
        self.protect = frozenset(protect)
        self.early = self.active and not self.matched and window(self.name)
        if self.early:
            if (not self.guard or not getattr(self, "adaptive", False)
                    or sorted(self.protect) != list(GUARDS)
                    or hasattr(self, "budget_impl") or hasattr(self, "joint")):
                raise ValueError("front requires R44 adaptive V, FP16 and the 4/14/45 guards")
            self.postponed = []
        self.centers = {}
        self.range_calls={}
        self.zero_calls={}
        self.used = {}
        self.pointers = {}
        self.scan_data = {}
        self.page_checks = {}
        if hasattr(self,"joint"):
            assert self.scan
            self.joint.begin()

    def __call__(self, q,k,v,table,seq,offsets,out,ctx,scale):
        args = q,k,v,table,seq,offsets,ctx,scale
        raw = q,k,v,table,seq,offsets,out,ctx,scale
        pos = native.history_calls.get(ctx,0)
        if not self.active:
            if pos in self.record:
                from .record import snapshot
                self.samples.append(snapshot(pos,args))
            return native.prefill_paged_attention(*raw)
        delay = self.early and ctx == 16384 and pos in EARLY
        if delay:
            # Keep the original metadata source and its cost. No speculative
            # FP8 PV: run FP16 here, reuse this calibration at 24K and 32K.
            from .v_policy import ZeroCenter
            assert pos not in self.centers and pos not in self.range_layers
            impl = ZeroCenter if pos == 0 else Workspace
            temp = impl(args, self.history, self.tail, self.name, self.cfg["block"], self.cfg["cols"])
            assert temp.parts is self.libs
            temp.calibrate()
            self.centers[pos] = temp.meta.clone()
            self.pointers[pos] = v.codes.data_ptr()
            self.postponed.append(pos)
            del temp
        if self.matched or ctx==8192 or pos in self.protect or delay:
            if not self.guard:
                return native.prefill_paged_attention(*raw)
            ws=self.fp_ws(args,*self.guard_paths)
            assert ws.parts is self.fplib and 0<=pos<48
            ws.run(out)
            self.fp_used.setdefault(ctx,[]).append(pos)
            if self.scan:
                ref=torch.empty_like(out)
                assert native.prefill_paged_attention(q,k,v,table,seq,offsets,ref,ctx,scale)
                self.fp_data.setdefault(ctx,[]).append(torch.stack((
                    (out.float()-ref.float()).square().sum(),ref.float().square().sum())))
                if hasattr(self,"alert"):
                    self.alert.inspect(self,pos,args,out,ref,self.fp_data[ctx][-1],False)
                out.copy_(ref)
            else:
                native.history_calls[ctx]=pos+1
            return True
        assert ctx in (16384,24576,32768) and pos<48
        assert out.is_contiguous() and out.dtype==torch.bfloat16
        assert q.codes.is_contiguous() and q.scales.is_contiguous()
        assert v.page_transposed and k.page_head_major
        # Only diagnostic passes synchronize to verify vLLM's physical page
        # table. All timed calls keep the same asynchronous schedule.
        if self.scan and ctx not in self.page_checks:
            ids = table[0, :ctx//64].tolist()
            assert len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<k.codes.shape[0]
            if self.page_checks:
                old=self.page_checks[ctx-8192]
                assert old==ids[:len(old)]
            self.page_checks[ctx]=ids
        impl=Workspace
        if pos in getattr(self,"range_layers",()):
            from .headroom import Scaled
            impl=Scaled
            self.range_calls.setdefault(ctx,[]).append(pos)
        wide=impl is not Workspace
        if getattr(self,"adaptive",False) and pos==0:
            from .v_policy import ZeroCenter
            impl=ZeroCenter
            self.zero_calls.setdefault(ctx,[]).append(pos)
        if hasattr(self,"budget_impl"):
            assert not wide and self.adaptive
            impl=self.budget_impl
        ws = impl(args,self.history,self.tail,self.name,self.cfg["block"],self.cfg["cols"])
        if hasattr(self,"budget_impl"):
            ws.zero=(pos==0)
        if wide:
            ws.factor=16
        assert ws.parts is self.libs
        if ctx==16384:
            assert pos not in self.pointers
            self.pointers[pos] = v.codes.data_ptr()
            ws.run(out)
            self.centers[pos] = ws.meta.clone()
        else:
            assert self.pointers[pos] == v.codes.data_ptr()
            ws.run(out,self.centers[pos])
        if self.scan:
            reference = torch.empty_like(out)
            assert native.prefill_paged_attention(q,k,v,table,seq,offsets,reference,ctx,scale)
            self.scan_data.setdefault(ctx,[]).append(torch.stack((
                (out.float()-reference.float()).square().sum(),reference.float().square().sum())))
            if hasattr(self,"alert"):
                self.alert.inspect(self,pos,args,out,reference,self.scan_data[ctx][-1],True)
            if hasattr(self,"joint"):
                self.joint.append(self,pos,args,out,reference)
            # Feed the same unperturbed hidden states into every subsequent layer.
            out.copy_(reference)
        else:
            native.history_calls[ctx]=pos+1
        self.used.setdefault(ctx,[]).append(pos)
        return True

    def finish(self):
        scan = {}
        if self.scan:
            for ctx,pairs in self.scan_data.items():
                z = torch.stack(pairs)
                assert torch.isfinite(z).all() and (z[:,1]>0).all()
                scan[ctx] = z.cpu().tolist()
        if self.scan and self.guard:
            for ctx,pairs in self.fp_data.items():
                z=torch.stack(pairs)
                assert torch.isfinite(z).all() and (z[:,1]>0).all()
                self.fp_scan[ctx]=z.cpu().tolist()
        if self.active and self.guard and not self.early:
            expected={ctx:([*range(48)] if ctx==8192 or self.matched else sorted(self.protect))
                      for ctx in (8192,16384,24576,32768)}
            assert self.fp_used=={k:v for k,v in expected.items() if v}
        if self.matched:
            assert not self.used and not self.centers
        elif self.active:
            indices = [i for i in range(48) if i not in self.protect]
            if not self.early:
                assert self.used == {ctx:indices for ctx in (16384,24576,32768)}
            assert len(self.centers)==len(indices) and len(set(self.pointers.values()))==len(indices)
        result = dict(active=self.active,variant=self.name,used=self.used,hashes=self.hashes,
                      protected=sorted(self.protect),calibrations=len(self.centers),scan=scan,
                      unique_pages={k:len(v) for k,v in self.page_checks.items()})
        if self.guard:
            result.update(fp_used=self.fp_used,fp_hashes=self.fp_hashes,matched=self.matched,
                          fp_scan=self.fp_scan)
        if self.active and not self.matched and getattr(self,"range_layers",()):
            expected=sorted(set(self.range_layers)-self.protect)
            assert self.range_calls==({ctx:expected for ctx in (16384,24576,32768)} if expected else {})
            result['v_range16']=self.range_calls
        if self.active and not self.matched and getattr(self,"adaptive",False):
            contexts = (24576,32768) if self.early else (16384,24576,32768)
            assert self.zero_calls==({} if 0 in self.protect else {ctx:[0] for ctx in contexts})
            result["zero_center"]=self.zero_calls
        if self.early:
            result["postponed"] = self.postponed
            assert set(self.centers) == set(self.pointers) == set(self.used[24576])
            check_window(result)
        if self.active and not self.matched and hasattr(self,"budget_impl"):
            assert not self.range_calls
            result["budget_limit"]=224
        if hasattr(self,"joint"):
            result["joint"]=self.joint.finish()
        if self.record:
            assert len(self.samples)==4*len(self.record)
            result["samples"]=self.samples
        self.centers.clear()
        self.active=False
        return result
