"""Optional exact BF16 exchange after deterministic INT32 Down accumulation."""
from __future__ import annotations

import torch

from moe_bins import invoke


def product(args):
    import dma_runtime
    import ordered_down
    from moe_columns import prepare
    inputs, inv = prepare(args)
    x, packed, rows, ws, plan, ids, acc = inputs
    dma_runtime.launch({"half":ordered_down.BINDINGS["scaled"]},"half",
                       x,packed,rows,ws,plan,ids,acc)
    return acc.view(torch.int32),inv


def restore(acc, inv, peer=None):
    assert acc.is_contiguous() and acc.shape==(32768,2048) and acc.dtype==torch.int32
    assert inv.numel()==32768 and inv.is_contiguous() and inv.dtype==torch.float32
    out = torch.empty_like(acc,dtype=torch.bfloat16)
    if peer is None:
        invoke("moe_exchange","moe_cast_local",48,acc,inv,out)
        return out
    assert peer.nbytes==out.numel()*out.element_size()
    invoke("moe_exchange","moe_cast_send",48,acc,inv,out,peer.remote_slots[peer.step])
    return out


def combine(local, inbox):
    assert local.shape==(32768,2048) and local.is_contiguous() and local.dtype==torch.bfloat16
    result = torch.empty_like(local)
    invoke("moe_exchange","moe_sum_bf16",48,local,inbox,result)
    return result

class Striped:
    """Pipeline cast, two-way TP SDMA and add. No concat, no shared allocations."""
    def __init__(self,peer,count,explicit=False):
        assert count in (2,4,8,16) and peer.nbytes==128<<20
        self.p=peer
        self.explicit=explicit
        self.count=count
        self.io=torch.npu.Stream()
        self.ready=[torch.npu.Event() for _ in range(count)]
        self.done=[torch.npu.Event() for _ in range(count)]

    def __call__(self,acc,inv):
        from moe_peer import copy,Address,P
        p=self.p
        assert acc.is_contiguous() and acc.shape==(32768,2048) and acc.dtype==torch.int32
        assert inv.numel()==32768 and inv.is_contiguous() and inv.dtype==torch.float32
        count=self.count
        temporary=torch.empty_like(acc,dtype=torch.bfloat16)
        output=torch.empty_like(temporary)
        spans=acc.chunk(count)
        factors=inv.view(-1).chunk(count)
        local=temporary.chunk(count)
        answer=output.chunk(count)
        portion=p.nbytes//count
        inbox=[]
        for i in range(count+1):
            if i<count:
                invoke("moe_exchange",f"moe_cast_{count}",48,spans[i],factors[i],local[i])
                self.ready[i].record()
                dest=Address(p.remote_slots[p.step].value+i*portion)
                if self.explicit:
                    stream=P(self.io.npu_stream)
                    self.ready[i].wait(self.io)
                    copy(dest,local[i],portion,stream)
                    inbox.append(Address(p.publish(stream).value+i*portion))
                    self.done[i].record(self.io)
                else:
                    with torch.npu.stream(self.io):
                        self.ready[i].wait()
                        copy(dest,local[i],portion)
                        inbox.append(Address(p.publish().value+i*portion))
                        self.done[i].record()
            if i:
                self.done[i-1].wait()
                invoke("moe_exchange",f"moe_add_{count}",48,local[i-1],inbox[i-1],answer[i-1])
        # A separate bidirectional fence closes the last consumers on both
        # streams before the next iteration can reuse these imported slots.
        p.publish()
        return output

def distributed(acc,inv,count,group=None):
    """Let HCCL consume each disjoint BF16 part without a concat."""
    import torch.distributed as dist
    assert count in (2,4,8,16)
    assert acc.is_contiguous() and acc.shape==(32768,2048) and acc.dtype==torch.int32
    assert inv.numel()==32768 and inv.is_contiguous() and inv.dtype==torch.float32
    result=torch.empty_like(acc,dtype=torch.bfloat16)
    tickets=[]
    for raw,factor,dst in zip(acc.chunk(count),inv.view(-1).chunk(count),result.chunk(count),strict=True):
        invoke("moe_exchange",f"moe_cast_{count}",48,raw,factor,dst)
        tickets.append(dist.all_reduce(dst,group=group,async_op=True))
    for work in tickets:
        work.wait()
    return result
