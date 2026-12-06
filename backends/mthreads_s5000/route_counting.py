"""Pack expert routes by counting within fixed-size chunks."""
import torch
import triton
import triton.language as tl



@triton.jit
def _counts(ids, partial, CHUNK: tl.constexpr, EXPERTS: tl.constexpr):
    chunk = tl.program_id(0)
    slots = chunk * CHUNK + tl.arange(0, CHUNK)
    experts = tl.load(ids + slots).to(tl.int32)
    histogram = tl.histogram(experts, EXPERTS)
    tl.store(partial + chunk * EXPERTS + tl.arange(0, EXPERTS), histogram)


@triton.jit
def _starts(partial, counts, starts, CHUNKS: tl.constexpr, EXPERTS: tl.constexpr):
    chunk = tl.arange(0, CHUNKS)
    expert = tl.arange(0, EXPERTS)
    location = chunk[:, None] * EXPERTS + expert[None, :]
    histogram = tl.load(partial + location)
    expert_counts = tl.sum(histogram, axis=0)
    expert_start = tl.cumsum(expert_counts, axis=0) - expert_counts
    chunk_start = tl.cumsum(histogram, axis=0) - histogram
    tl.store(counts + expert, expert_counts)
    tl.store(starts + location, expert_start[None, :] + chunk_start)


@triton.jit
def _assign(ids, cursors, order, CHUNK: tl.constexpr, EXPERTS: tl.constexpr):
    chunk = tl.program_id(0)
    slots = chunk * CHUNK + tl.arange(0, CHUNK)
    experts = tl.load(ids + slots).to(tl.int32)
    position = tl.atomic_add(cursors + chunk * EXPERTS + experts, 1, sem="relaxed")
    tl.store(order + position, slots)


def count_routes(ids, chunk=512):
    """Produce an expert-grouped permutation and device counts for Qwen3 top-k."""
    if ids.shape != (8192,8) or not ids.is_contiguous() or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError("expected the local Qwen3 MoE route matrix")
    slots=ids.numel()
    experts=128
    chunks=slots//chunk
    partial=torch.empty((chunks,experts),device=ids.device,dtype=torch.int32)
    starts=torch.empty_like(partial)
    counts=torch.empty((experts,),device=ids.device,dtype=torch.int32)
    order=torch.empty((slots,),device=ids.device,dtype=torch.int32)
    _counts[(chunks,)](ids,partial,chunk,experts,num_warps=4)
    _starts[(1,)](partial,counts,starts,chunks,experts,num_warps=8 if chunk==512 else 16)
    _assign[(chunks,)](ids,starts,order,chunk,experts,num_warps=4)
    return order,counts


