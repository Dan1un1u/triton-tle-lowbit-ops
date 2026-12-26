"""Opt-in vLLM adapter. Keep the frozen launcher and Decode path immutable."""
import json
from pathlib import Path
import hashlib
import torch

from backends.mthreads_s5000 import native_prefill_experiment as native
from backends.mthreads_s5000 import portable_runtime as portable
from .runtime import Workspace, entries


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


class Binding:
    """One request, four sequential chunks, one rank. No prefix cache."""
    def __init__(self):
        cfg = json.loads(Path("/pv-proof.json").read_text())
        self.name = cfg["variant"]
        self.cfg = cfg
        self.history = "/tested-history.so"
        self.tail = "/pv-tail.so"
        self.libs, _ = entries(self.history,self.tail)
        self.hashes = [digest(lib._name) for lib,_ in self.libs]
        assert self.hashes == [m["candidate.so"] for m in cfg["builds"]]
        assert cfg["runtime"]==digest(Path(__file__).with_name("runtime.py"))
        assert native.history_candidate is None
        assert portable.prefill_paged_attention is native.prefill_paged_attention
        portable.prefill_paged_attention = self
        self.active = False

    def begin(self, mode, protect):
        self.active = mode != "frozen"
        self.scan = mode=="compare"
        self.protect = frozenset(protect)
        self.centers = {}
        self.used = {}
        self.pointers = {}
        self.scan_data = {}

    def __call__(self, q,k,v,table,seq,offsets,out,ctx,scale):
        args = q,k,v,table,seq,offsets,ctx,scale
        raw = q,k,v,table,seq,offsets,out,ctx,scale
        pos = native.history_calls.get(ctx,0)
        if not self.active or ctx==8192 or pos in self.protect:
            return native.prefill_paged_attention(*raw)
        assert ctx in (16384,24576,32768) and pos<48
        assert out.is_contiguous() and out.dtype==torch.bfloat16
        assert q.codes.is_contiguous() and q.scales.is_contiguous()
        assert v.page_transposed and k.page_head_major
        ws = Workspace(args,self.history,self.tail,self.name,self.cfg["block"],self.cfg["cols"])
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
                scan[ctx] = z.cpu().tolist()
        if self.active:
            indices = [i for i in range(48) if i not in self.protect]
            assert self.used == {ctx:indices for ctx in (16384,24576,32768)}
            assert len(self.centers)==len(indices) and len(set(self.pointers.values()))==len(indices)
        result = dict(active=self.active,variant=self.name,used=self.used,hashes=self.hashes,
                      protected=sorted(self.protect),calibrations=len(self.centers),scan=scan)
        self.centers.clear()
        self.active=False
        return result
