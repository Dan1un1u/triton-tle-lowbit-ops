"""A bounded pointer projection into a single NZ int8 expert-weight allocation.

No torch view of NZ storage is needed. Triton's compiled launcher consumes a
tensor-like object's data_ptr(). The owning tensor stays alive through the
whole request. Never feed this pointer to a kernel expecting the packed copy.
"""
from __future__ import annotations

EXPERTS, K, N = 128, 384, 2048
LAYOUTS=("nz-strided","nz-bulk")


class Panel:
    __slots__ = ("owner","start","offset","dtype","device","width")

    def __init__(self, weight, start, width):
        if start<0 or width<1 or (start|width)%256 or start+width>N:
            raise ValueError("unaligned or out-of-range physical NZ panel")
        self.owner=weight
        self.start=start
        self.width=width
        self.offset=start*K
        self.dtype=weight.dtype
        self.device=weight.device

    def size(self, dim=None):
        """Logical shape for FlagTree's msprof hook. Physical strides stay NZ.

        Only the launcher reads this metadata. The kernel uses full expert
        strides and a bounded pointer, never an ND view of this shape.
        """
        dims=(EXPERTS,K,self.width)
        return dims if dim is None else dims[dim]

    def data_ptr(self):
        return self.owner.data_ptr()+self.offset


def assert_nz(weight):
    import torch
    import torch_npu
    if not (weight.dtype==torch.int8 and weight.device.type=="npu" and
            tuple(weight.shape)==(EXPERTS,K,N) and weight.storage_offset()==0 and
            torch_npu.get_npu_format(weight)==29 and weight.data_ptr()%32==0 and
            weight.untyped_storage().nbytes()==EXPERTS*K*N):
        raise ValueError(("Down needs an unshifted int8 NZ weight [128,384,2048]",
                          str(weight.dtype),weight.device.type,tuple(weight.shape),
                          weight.storage_offset(),torch_npu.get_npu_format(weight),
                          weight.untyped_storage().nbytes(),weight.data_ptr()%32))


def repack(weight):
    """Untimed one-layer reference for the inherited verifier."""
    import torch_npu
    assert_nz(weight)
    nd=torch_npu.npu_format_cast(weight,2).contiguous()
    return nd.view(EXPERTS,K//128,128,N//256,256).permute(0,3,1,4,2).contiguous()


def replay_nz(packed):
    """Only in isolated replay, recover the runtime layout from an old capture."""
    import torch
    import torch_npu
    if tuple(packed.shape)!=(EXPERTS,N//256,K//128,256,128) or not packed.is_contiguous():
        raise ValueError("wrong captured Down panel")
    # A contiguous five-dimensional allocation viewed as [E,K,N] can retain
    # the old base sizes in its NPU storage descriptor. Casting that view
    # straight to NZ pads the old eight-panel dimension to 16. Materialize a
    # real rank-three input just once, outside timing, as in the model.
    torch.npu.config.allow_internal_format=True
    nd=torch.empty((EXPERTS,K,N),device=packed.device,dtype=packed.dtype)
    nd.copy_(packed.permute(0,2,4,1,3).contiguous().view(EXPERTS,K,N))
    weight=torch_npu.npu_format_cast(nd,29)
    assert_nz(weight)
    if not torch.equal(repack(weight),packed):
        raise ValueError("NZ round trip")
    return weight

def replay_input(root,packed):
    """Choose the physical input of the compiled arm before capture and timing.

    The comparison arm can still require the original layout. Its tensor must
    remain separate, even on a device on which both layouts have the same size.
    """
    from pathlib import Path
    import json
    spec=json.loads((Path(root)/"index.json").read_bytes())["settings"]
    layout=spec.get("weight_layout","packed")
    if layout=="packed":
        return packed
    if layout not in LAYOUTS or spec["widths"]!=[512]:
        raise ValueError("unknown Down layout for replay")
    return replay_nz(packed)


# Per private model worker. Never serialize addresses or retain tensor views.
_PREFILL={}
_DECODE={}
_SCRATCH=0
_RUNTIME=None


def remember(table,ordinal,w):
    assert_nz(w)
    if not 0<=ordinal<48 or table.setdefault(ordinal,w.data_ptr())!=w.data_ptr():
        raise ValueError("the expert allocation changed between requests")
    if len(table)==48 and len(set(table.values()))!=48:
        raise ValueError("unexpected alias between layers")


def capture(ordinal,w):
    remember(_DECODE,ordinal,w)


def select(runtime,ordinal,w):
    """Unmodified paired arms retain the ordinary cache for timed controls.

    A standalone direct-weight engine still runs old calibration/reference
    kernels. Give them one transient pack at a time. No reference to that
    tensor may enter the 48-layer cache.
    """
    global _RUNTIME,_SCRATCH
    import moe_live
    if _RUNTIME is not None and _RUNTIME is not runtime:
        raise ValueError("this model session cannot share prefill state")
    _RUNTIME=runtime
    remember(_PREFILL,ordinal,w)
    plan=moe_live.PLAN
    opts=plan["nz_storage"]
    active=moe_live.STATE
    if active and (active["choice"]==plan["candidate"] or
                   (active["choice"]=="parent" and plan.get("comparison")=="policy_only")):
        if _DECODE.get(ordinal)!=w.data_ptr():
            raise RuntimeError("the Decode graph and Prefill do not use the same Down weight")
        active.setdefault("native_weight",[]).append(ordinal)
        return w
    if opts["mode"]=="paired":
        return runtime.pack_weight(w)
    if runtime.tle_weights:
        raise RuntimeError("packed Down weight was retained in a single-layout engine")
    _SCRATCH+=1
    return repack(w)


def format_report():
    count=len(_RUNTIME.tle_weights) if _RUNTIME else 0
    return dict(original_layers=len(_PREFILL),copies=count,transient_calls=_SCRATCH)


def status(plan,state):
    import torch
    cfg=plan["nz_storage"]
    same=sorted(_PREFILL)==list(range(48)) and _PREFILL==_DECODE
    direct=state["choice"]==plan["candidate"] or (
            state["choice"]=="parent" and plan.get("comparison")=="policy_only")
    hits=state.get("native_weight",[])
    if hits!=(state["down"] if direct else []) or not same:
        raise ValueError("incomplete graph-to-prefill weight proof")
    copies=_RUNTIME.tle_weights
    if len(copies)!=(48 if cfg["mode"]=="paired" else 0):
        raise ValueError("unexpected retained layers")
    if copies and (set(copies)!=set(_PREFILL.values()) or
                   any(a.data_ptr()!=key or b.data_ptr()==key for key,(a,b) in copies.items())):
        raise ValueError("invalid retained allocation")
    return dict(format=29,mode=cfg["mode"],layout=cfg["layout"] if direct else "packed",
                same_storage_layers=len(_DECODE),direct_layers=len(hits),
                original_bytes=EXPERTS*K*N*len(_PREFILL),
                copy_bytes=sum(x.numel()*x.element_size() for _,x in copies.values()),
                allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved(),
                **format_report())
