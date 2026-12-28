"""Native INT8 Decode QK with query reuse across four physical KV pages."""

import os

import torch
import triton
import triton.language as tl

from portable.int8_dot import restore_kunlun_int8_units

_FP16_QK_CAPTURE_CALLS = 0
_FP16_QK_STAGED_CAPTURE_CALLS = 0
_PAIR_PAGE_QK_CAPTURE_CALLS = 0


@triton.jit
def qk_reuse_query(q,k,scores,CODE_PAGE:tl.constexpr,FP16_BRIDGE:tl.constexpr,PAGE_MAJOR:tl.constexpr=False):
    head, part = tl.program_id(0), tl.program_id(1)
    local_row = tl.arange(0, 8)
    slot = tl.arange(0, 128)
    dim = tl.arange(0, 128)
    rows = head * 8 + local_row
    cache_row = slot * 4 + head
    query = tl.load(q + rows[:, None] * 128 + dim[None, :])
    # Keep the working set of each native dot at 128 keys.
    for tile in tl.static_range(4):
        page = part * 4 + tile
        key = tl.load(k + page * CODE_PAGE + cache_row[:, None] * 128 + dim[None, :])
        acc = tl.dot(query, tl.trans(key), out_dtype=tl.int32)
        if FP16_BRIDGE:
            logits = acc.to(tl.float32).to(tl.float16)
        else:
            logits = restore_kunlun_int8_units(acc)
        if PAGE_MAJOR:
            origin = (page * 32 + rows[:, None]) * 128
        else:
            origin = (rows[:, None] * 260 + page) * 128
        tl.store(scores + origin + slot[None, :], logits)


@triton.jit
def qk_reuse_query_staged(q, k, scores, STRIDE:tl.constexpr,
                       PAGES:tl.constexpr, RECT:tl.constexpr, STORE_RECT:tl.constexpr,
                       PAGE_MAJOR:tl.constexpr):
    head, part = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, 8)
    slot = tl.arange(0, 128)
    dim = tl.arange(0, 128)
    query = tl.load(q + (head*8+rows[:,None])*128+dim[None,:])
    for i in tl.static_range(PAGES):
        page = part*PAGES+i
        base = k + page*STRIDE + head*128
        if RECT:
            block = tl.make_block_ptr(base, shape=(128,128), strides=(512,1), offsets=(0,0),
                                      block_shape=(128,128), order=(1,0))
            key = tl.load(block)
        else:
            key = tl.load(base+slot[:,None]*512+dim[None,:])
        acc = tl.dot(query, tl.trans(key), out_dtype=tl.int32)
        logits = acc.to(tl.float32).to(tl.float16)
        if PAGE_MAJOR:
            base = scores + (page*32+head*8)*128
            output_step = 128
        else:
            base = scores + (head*8*260+page)*128
            output_step = 260*128
        if STORE_RECT:
            block = tl.make_block_ptr(base, shape=(8,128), strides=(output_step,1), offsets=(0,0),
                                      block_shape=(8,128), order=(1,0))
            tl.store(block, logits)
        else:
            tl.store(base+rows[:,None]*output_step+slot[None,:],logits)


def reuse_query_qk(q, k, scores, *, page_major=False, live=None):
    """Launch for the tested geometry of 260 pages, 4 KV heads and 32 Q heads."""
    global _FP16_QK_CAPTURE_CALLS, _FP16_QK_STAGED_CAPTURE_CALLS
    use_bridge = scores.dtype == torch.float16
    staged = (
        os.environ.get("FLAGOS_P800_DECODE_QK_PIPELINE") == "1"
        and use_bridge and page_major
        and q.is_contiguous() and scores.is_contiguous()
        and k.stride()[1:] == (512,128,1)
    )
    if live is not None and not staged:
        raise RuntimeError("Active physical groups require staged page-major QK")
    pair=live is not None and live[1][0]=="dense2"
    if live is not None and live[1][0] not in ("dense","dense2"):
        from .decode_active import qk_static
        flags,(kind,step,_,_)=live
        if kind!="static1":
            raise RuntimeError("Only explicitly verified QK variants may be used")
        qk_static[(260,)](q,k,scores,flags,k.stride(0),step,
                          enable_fp_fusion=False,num_stages=1)
    elif staged:
        # Keep the full physical grid, only change the unrolled group.
        pages=2 if pair else 4
        qk_reuse_query_staged[(4,260//pages)](
            q,k,scores,k.stride(0),pages,True,True,True,enable_fp_fusion=False,num_stages=2,
        )
    else:
        qk_reuse_query[(4,65)](
            q,k,scores,k.stride(0),use_bridge,page_major,enable_fp_fusion=False,num_stages=1,
        )
    if use_bridge and torch.cuda.is_current_stream_capturing():
        global _PAIR_PAGE_QK_CAPTURE_CALLS
        _PAIR_PAGE_QK_CAPTURE_CALLS += int(pair)
        _FP16_QK_CAPTURE_CALLS += 1
        _FP16_QK_STAGED_CAPTURE_CALLS += int(staged)
