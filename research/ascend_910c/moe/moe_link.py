"""Optional one-token IPC in an isolated Decode graph, immediately after local MoE."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
import moe_token
import moe_peer

ROOT=Path(__file__).resolve().parent


def install(ctx,worker,spec,secondary=False):
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    reducer=worker.flagos_tp_sum
    handle="_moe_comparison_link" if secondary else "_moe_link"
    if getattr(worker,handle,None) is not None:
        raise RuntimeError("duplicate one-token session")
    link=moe_token.Transport(ROOT/"peer_objects"/"small_peer.o",spec["binary"],
                             spec["lanes"],group=reducer.tp_group)
    setattr(worker,handle,link)
    owner=type(reducer.direct)
    native=owner.__call__
    down=worker._native_down
    previous=down.observe
    pending=None
    counts=[0,0]
    def active():
        return getattr(_EXTRA_CTX,"capturing",False) and reducer.capture_mode=="moe"

    dual=None
    if spec.get("pull_width"):
        import decode_down_worker
        import moe_dual
        from moe_graph import verify
        from moe_live import PLAN
        verify(moe_dual,PLAN)
        if link.lanes!=2:
            raise ValueError("pull transport requires two lanes")
        dual=moe_dual.Dual(link,spec["pull_width"])
        old=decode_down_worker.tail

        def tail(acc,prefix,order,row_scale,scale,probabilities,**kwargs):
            if not active():
                return old(acc,prefix,order,row_scale,scale,probabilities,**kwargs)
            if not kwargs.get("raw") or kwargs.get("expert_ids") is None:
                raise RuntimeError("pull tail requires raw INT32 and unsorted expert IDs")
            return dual.tail(acc,kwargs["expert_ids"],order,row_scale,scale,probabilities)
        ctx.enter_context(patch.object(decode_down_worker,"tail",tail))

    def mark(x,w,raw,order,row_scale,scale,probabilities,output):
        nonlocal pending
        if active():
            if pending is not None or raw.shape!=(8,2048) or raw.dtype!=torch.int32:
                raise RuntimeError("unmatched MoE partial")
            pending=output.data_ptr()
        return previous(x,w,raw,order,row_scale,scale,probabilities,output)

    def reduce(self,partial):
        nonlocal pending
        if self is not reducer.direct or not active():
            return native(self,partial)
        if pending is None:
            counts[1]+=1
            return native(self,partial)
        if pending!=partial.data_ptr():
            raise RuntimeError("unexpected producer of single token communication")
        pending=None
        counts[0]+=1
        return (dual or link).reduce(partial)

    ctx.enter_context(patch.object(down,"observe",mark))
    ctx.enter_context(patch.object(owner,"__call__",reduce))

    def finish():
        if (pending is not None or link.peer.step or counts[0]!=link.calls or
                sum(counts)!=reducer.calls["moe"] or counts[0]!=down.captured-before):
            raise RuntimeError("incomplete single token communication")
        result=dict(rank=worker.rank,sent=counts[0],other=counts[1],binary=link.pin,
                    lanes=link.lanes,private_bytes=2*link.peer.nbytes)
        if dual:
            if dual.stores!=counts[0] or dual.pending is not None or not dual.kernel:
                raise RuntimeError("unbalanced write and acquire in Decode")
            result.update(pull_width=dual.block,stores=dual.stores,tail=dual.kernel)
        return result
    before=down.captured
    return finish


def close(worker):
    link=worker._moe_link
    if not link or link.peer.step:
        raise RuntimeError("missing or unbalanced token transfer")
    link.close()
    worker._moe_link=None
    result=dict(rank=worker.rank,closed=True,sent=link.calls)
    control=getattr(worker,"_moe_comparison_link",None)
    if control is not None:
        if control.peer.step or control is link:
            raise RuntimeError("unbalanced or reused secondary transport")
        control.close()
        worker._moe_comparison_link=None
        result["control"]=dict(closed=True,sent=control.calls)
    return result
