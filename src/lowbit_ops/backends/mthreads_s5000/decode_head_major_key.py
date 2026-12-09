"""Page-parallel W8A8 Decode for the S5000 value-cache layout."""

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _load_two(k_desc,v_desc,ks,vs,table,length,split,kv_head,
              PAGES:tl.constexpr,SPLITS:tl.constexpr,KROWS:tl.constexpr,VROWS:tl.constexpr,
              KSTRIDE:tl.constexpr,VSTRIDE:tl.constexpr):
    p0=tl.load(table+split, (split<SPLITS)&(split*64<length), -1).to(tl.int32)
    p1=tl.load(table+split+1, (split+1<SPLITS)&((split+1)*64<length), -1).to(tl.int32)
    live0=(p0>=0)&(p0<PAGES)
    live1=(p1>=0)&(p1<PAGES)
    p0=tl.where(live0,p0,0)
    p1=tl.where(live1,p1,0)
    slot=tl.arange(0,64)
    good0=live0 & (split*64+slot<length)
    good1=live1 & ((split+1)*64+slot<length)
    k0=k_desc.load([p0*KROWS,kv_head*128])
    k1=k_desc.load([p1*KROWS,kv_head*128])
    v0=v_desc.load([p0*VROWS+kv_head*128,0])
    v1=v_desc.load([p1*VROWS+kv_head*128,0])
    scale_row=slot*4+kv_head
    sk0=tl.load(ks+p0*KSTRIDE+scale_row,good0,0)
    sk1=tl.load(ks+p1*KSTRIDE+scale_row,good1,0)
    sv0=tl.load(vs+p0*VSTRIDE+scale_row,good0,0)
    sv1=tl.load(vs+p1*VSTRIDE+scale_row,good1,0)
    key=tl.join(k0,k1).permute(2,0,1).reshape(128,128)
    val=tl.join(v0,v1).permute(0,2,1).reshape(128,128)
    sk=tl.join(sk0,sk1).permute(1,0).reshape(128)
    sv=tl.join(sv0,sv1).permute(1,0).reshape(128)
    valid=tl.join(good0,good1).permute(1,0).reshape(128)
    return key,val,sk,sv,valid


@triton.jit
def _decode_grouped_pages(q,qs,k_desc,v_desc,ks,vs,table,lens,partial,maxima,sums,
                          PAGES:tl.constexpr,SPLITS:tl.constexpr,KROWS:tl.constexpr,VROWS:tl.constexpr,
                          KSTRIDE:tl.constexpr,VSTRIDE:tl.constexpr,GROUPS:tl.constexpr,TEMP:tl.constexpr):
    group=tl.program_id(0)
    kv_head=tl.program_id(1)
    length=tl.maximum(tl.minimum(tl.load(lens),64*SPLITS),0)
    q_index=tl.arange(0,16)
    h=kv_head*8+q_index
    dim=tl.arange(0,128)
    if group*2*64<length:
        q_row=tl.load(q+h[:,None]*128+dim[None,:],q_index[:,None]<8,0)
        q_scale=tl.load(qs+h,q_index<8,0.0)
        key,value,sk,sv,valid=_load_two(k_desc,v_desc,ks,vs,table,length,group*2,kv_head,
                                      PAGES,SPLITS,KROWS,VROWS,KSTRIDE,VSTRIDE)
        qk=tl.dot(key,tl.trans(q_row),out_dtype=tl.int32)
        score=qk.to(tl.float32)*(sk[:,None]*q_scale[None,:]*TEMP)
        score=tl.where(valid[:,None] & (q_index[None,:]<8),score,-float("inf"))
        largest=tl.max(score,axis=0)
        stable=tl.where(largest == -float("inf"),0.0,largest)
        p=tl.exp2(score-stable[None,:])
        denominator=tl.sum(p,axis=0)
        out=tl.dot(value.to(tl.float16),(p*sv[:,None]).to(tl.float16),out_dtype=tl.float32)
    else:
        largest=tl.full((16,),-float("inf"),tl.float32)
        denominator=tl.full((16,),0.0,tl.float32)
        out=tl.full((128,16),0.0,tl.float32)
    tl.store(maxima+h*GROUPS+group,largest,q_index<8)
    tl.store(sums+h*GROUPS+group,denominator,q_index<8)
    dst=(group*32+h[:,None])*128+dim[None,:]
    tl.store(partial+dst,tl.trans(out),q_index[:,None]<8)



@triton.jit
def _page_pair(
    table, length, group, PAGES: tl.constexpr, SPLITS: tl.constexpr,
):
    slot = tl.arange(0, 64)
    first = group * 2
    second = first + 1
    p0 = tl.load(table + first, (first < SPLITS) & (first * 64 < length), -1)
    p1 = tl.load(table + second, (second < SPLITS) & (second * 64 < length), -1)
    live0 = (p0 >= 0) & (p0 < PAGES)
    live1 = (p1 >= 0) & (p1 < PAGES)
    p0 = tl.where(live0, p0, 0).to(tl.int32)
    p1 = tl.where(live1, p1, 0).to(tl.int32)
    valid0 = live0 & (first * 64 + slot < length)
    valid1 = live1 & (second * 64 + slot < length)
    return p0, p1, valid0, valid1


@triton.jit
def _decode_pair_head_major_key(
    q, qs, k_desc, v_desc, ks, vs, table, lens, partial, maxima, sums,
    PAGES: tl.constexpr, SPLITS: tl.constexpr, KROWS: tl.constexpr, VROWS: tl.constexpr,
    KSTRIDE: tl.constexpr, VSTRIDE: tl.constexpr, GROUPS: tl.constexpr, TEMP: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    group = tl.program_id(0)
    kv_head = tl.program_id(1)
    length = tl.minimum(tl.maximum(tl.load(lens), 0), SPLITS * 64)
    query = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    head = kv_head * 8 + query
    query_valid = query < 8
    if group * 128 < length:
        p0, p1, key_valid0, key_valid1 = _page_pair(table, length, group, PAGES, SPLITS)
        slot = tl.arange(0, 64)
        row_offset = kv_head * 64 + slot if HEAD_MAJOR else slot * 4 + kv_head
        q_tile = tl.load(q + head[:, None] * 128 + dim[None, :], query_valid[:, None], 0)
        q_scale = tl.load(qs + head, query_valid, 0.0)
        k0 = k_desc.load([p0 * KROWS + kv_head * 64, 0])
        if HEAD_MAJOR:
            sk0 = tl.load(ks + p0 * KSTRIDE + row_offset)
        else:
            sk0 = tl.load(ks + p0 * KSTRIDE + row_offset, key_valid0, 0.0)
        s0 = tl.dot(k0, tl.trans(q_tile), out_dtype=tl.int32).to(tl.float32)
        s0 = tl.where(key_valid0[:, None] & query_valid[None, :],
                      s0 * (sk0[:, None] * q_scale[None, :] * TEMP), -float("inf"))
        k1 = k_desc.load([p1 * KROWS + kv_head * 64, 0])
        if HEAD_MAJOR:
            sk1 = tl.load(ks + p1 * KSTRIDE + row_offset)
        else:
            sk1 = tl.load(ks + p1 * KSTRIDE + row_offset, key_valid1, 0.0)
        s1 = tl.dot(k1, tl.trans(q_tile), out_dtype=tl.int32).to(tl.float32)
        s1 = tl.where(key_valid1[:, None] & query_valid[None, :],
                      s1 * (sk1[:, None] * q_scale[None, :] * TEMP), -float("inf"))
        row_max = tl.max(tl.maximum(s0, s1), axis=0)
        anchor = tl.where(row_max == -float("inf"), 0.0, row_max)
        p0_w = tl.exp2(s0 - anchor[None, :])
        p1_w = tl.exp2(s1 - anchor[None, :])
        # Combine the same token offsets across both pages before reducing.
        row_sum = tl.sum(p0_w + p1_w, axis=0)

        # Load each V tile after its probabilities are ready to limit shared-memory use.
        v0 = v_desc.load([p0 * VROWS + kv_head * 128, 0])
        if HEAD_MAJOR:
            sv0 = tl.where(key_valid0, tl.load(vs + p0 * VSTRIDE + row_offset), 0.0)
        else:
            sv0 = tl.load(vs + p0 * VSTRIDE + row_offset, key_valid0, 0.0)
        pv0 = tl.dot(v0.to(tl.float16), (p0_w * sv0[:, None]).to(tl.float16),
                     out_dtype=tl.float32)
        v1 = v_desc.load([p1 * VROWS + kv_head * 128, 0])
        if HEAD_MAJOR:
            sv1 = tl.where(key_valid1, tl.load(vs + p1 * VSTRIDE + row_offset), 0.0)
        else:
            sv1 = tl.load(vs + p1 * VSTRIDE + row_offset, key_valid1, 0.0)
        result = tl.dot(v1.to(tl.float16), (p1_w * sv1[:, None]).to(tl.float16),
                        pv0, out_dtype=tl.float32)
    else:
        row_max = tl.full((16,), -float("inf"), tl.float32)
        row_sum = tl.zeros((16,), tl.float32)
        result = tl.zeros((128, 16), tl.float32)
    tl.store(maxima + head * GROUPS + group, row_max, query_valid)
    tl.store(sums + head * GROUPS + group, row_sum, query_valid)
    offset = (group * 32 + head[:, None]) * 128 + dim[None, :]
    tl.store(partial + offset, tl.trans(result), query_valid[:, None])


@triton.jit
def _combine_decode_attention(partial, maxima, sums, out,
                              width: tl.constexpr, splits: tl.constexpr, block_splits: tl.constexpr,
                              block_width: tl.constexpr, heads: tl.constexpr):
    head = tl.program_id(0)
    dim = tl.program_id(1) * block_width + tl.arange(0, block_width)
    split = tl.arange(0, block_splits)
    row = head * splits + split
    local_max = tl.load(maxima + row, split < splits, -float("inf"))
    local_sum = tl.load(sums + row, split < splits, 0.0)
    max_score = tl.max(local_max, axis=0)
    finite_max = tl.where(max_score == -float("inf"), 0.0, max_score)
    weights = tl.exp2(local_max - finite_max)
    denominator = tl.maximum(tl.sum(local_sum * weights, axis=0), 1.0)
    tile = (split[:, None] * heads + head) * width + dim[None, :]
    value = tl.load(partial + tile, split[:, None] < splits, 0.0)
    tl.store(out + head * width + dim, tl.sum(value * weights[:, None], axis=0) / denominator)


@triton.jit
def _combine_decode_with_tail(partial, maxima, sums, out,
                              width: tl.constexpr, splits: tl.constexpr, prefix: tl.constexpr,
                              block_width: tl.constexpr, heads: tl.constexpr):
    head = tl.program_id(0)
    dim = tl.program_id(1) * block_width + tl.arange(0, block_width)
    split = tl.arange(0, prefix)
    row = head * splits + split
    local_max = tl.load(maxima + row)
    local_sum = tl.load(sums + row)
    peak = tl.max(local_max, axis=0)
    for tail in tl.static_range(prefix, splits):
        peak = tl.maximum(peak, tl.load(maxima + head * splits + tail))
    anchor = tl.where(peak == -float("inf"), 0.0, peak)
    weight = tl.exp2(local_max - anchor)
    denominator = tl.sum(local_sum * weight, axis=0)
    tile = (split[:, None] * heads + head) * width + dim[None, :]
    numerator = tl.sum(tl.load(partial + tile) * weight[:, None], axis=0)

    for tail in tl.static_range(prefix, splits):
        tail_row = head * splits + tail
        tail_weight = tl.exp2(tl.load(maxima + tail_row) - anchor)
        denominator += tl.load(sums + tail_row) * tail_weight
        tail_tile = (tail * heads + head) * width + dim
        numerator += tl.load(partial + tail_tile) * tail_weight

    tl.store(out + head * width + dim, numerator / tl.maximum(denominator, 1.0))


def decode_paged_attention(q, k, v, block_table, seq_lens, out, softmax_scale, head_scales=None):
    """Write the single-token result when the S5000 page kernel fits the workload."""
    pages, page_size, kv_heads, width = k.codes.shape
    if (q.codes.device.type != "musa" or q.bits != 8 or not v.page_transposed
            or (page_size, kv_heads, width, v.width) != (64, 4, 128, 128)
            or q.codes.shape != (1, 32, 128) or out.shape != q.codes.shape
            or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or block_table.ndim != 2 or block_table.size(0) != 1
            or not block_table.is_contiguous() or seq_lens.numel() != 1
            or block_table.size(1) not in (514, 515)
            or k.codes.stride()[1:] != (width, page_size * width, 1)):
        return False

    k_width = kv_heads * width
    k_page_rows = k.codes.stride(0) // width
    v_page_rows = v.codes.stride(0) // page_size
    k_codes = k.codes.permute(0, 2, 1, 3)
    k_desc = TensorDescriptor(k_codes, [(pages - 1) * k_page_rows + kv_heads * page_size, width],
                              [width, 1], [page_size, width])
    v_codes = v.codes.permute(0, 2, 3, 1)
    v_desc = TensorDescriptor(v_codes, [(pages - 1) * v_page_rows + k_width, page_size],
                              [page_size, 1], [width, page_size])
    heads = q.codes.size(1)
    splits = block_table.size(1)
    # A pair of logical pages shares one FP32 local numerator and statistic.
    groups = triton.cdiv(splits, 2)
    partial = torch.empty((groups, heads, width), device=out.device, dtype=torch.float32)
    maxima = torch.empty((heads, groups), device=out.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    if splits >= 514:
        k_scale, v_scale = head_scales if head_scales is not None else (k.scales, v.scales)
        _decode_pair_head_major_key[(groups, kv_heads)](
            q.codes, q.scales, k_desc, v_desc, k_scale, v_scale, block_table, seq_lens,
            partial, maxima, sums, pages, splits, k_page_rows, v_page_rows,
            k_scale.stride(0), v_scale.stride(0), groups, softmax_scale * math.log2(math.e),
            head_scales is not None, num_warps=4, num_stages=1,
        )
    else:
        _decode_grouped_pages[(groups, kv_heads)](
            q.codes, q.scales, k_desc, v_desc, k.scales, v.scales, block_table, seq_lens,
            partial, maxima, sums, pages, splits, k_page_rows, v_page_rows,
            k.scales.stride(0), v.scales.stride(0), groups, softmax_scale * math.log2(math.e),
            num_warps=8, num_stages=1,
        )
    if groups > 256:
        columns = 32
        _combine_decode_with_tail[(heads, width // columns)](
            partial, maxima, sums, out, width, groups, 256, columns, heads,
            num_warps=4, num_stages=1,
        )
    else:
        columns = 16
        _combine_decode_attention[(heads, width // columns)](
            partial, maxima, sums, out, width, groups, triton.next_power_of_2(groups), columns, heads,
            num_warps=4, num_stages=1,
        )
    return True
