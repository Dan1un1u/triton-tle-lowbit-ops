"""Device-side calibration, stable-range cohort formation, and inverse row map."""
from functools import lru_cache
import math
import os
from pathlib import Path

import torch
from weakref import ref
from launch_sdnn import SdnnKernel
import pv_features
from pv_features import PREFIX_SAMPLE, RECENT, RECENT_BIAS, HEAD_ROWS, direct_heads

USE_VISIBLE_PREFIX = False
USE_VECTOR_BUCKETS = False
PREFIX_SAMPLE_KEYS = 192
PREFIX_SAMPLE_LANES = 3
HISTORY_SAMPLE_KEYS = 192
PEAK_ONLY_SAMPLE_BY_CONTEXT = {}
DIRECT_QUERY_CONTEXTS = ()
DIAGNOSTIC_SHORT_HEADS = ()
DIRECT_QUERY_LAUNCHES = {}
PEAK_MASS_MULTIPLIER=1.
PIPELINED_CALIBRATION_CALLS = {}

_ROWS=256
_GROUP=32
_REGION=512
_REGIONS=512
_LN2=math.log(2.)


@lru_cache(maxsize=4)
def layout_indices(device):
    order=(torch.arange(32*8192)
           .view(4,8,16,8,64).permute(2,0,3,1,4).contiguous().view(-1))
    regions=torch.arange(_REGIONS,dtype=torch.int64)[:,None]*_REGION
    ranks=torch.arange(_REGION,dtype=torch.int64)[None,:].expand(_REGIONS,-1).contiguous()
    return order.to(device),regions.to(device),ranks.to(device)


def sample_indices(context,query_count):
    if context == query_count:
        return torch.arange(192)
    count=max(context-query_count,384)//384*384
    return torch.cat((torch.arange(64),64+torch.arange(128)*(count-1-64)//127))


def make_region_plan(maxima,masses,region_offsets,ranks,bank_bits=None, use_headroom=False):
    old_center=maxima+3.*_LN2
    # The sample contains the observed maximum, so the exact normalized
    # sample mass is at least one even at the LUT approximation boundary.
    exponent=torch.floor(torch.log2(torch.clamp(masses*.99,min=1.)))
    max_center=maxima+(4.+exponent)*_LN2
    if use_headroom:
        # Keep a margin above the 0.05 normalized mass guard.
        max_center=maxima+torch.log(torch.clamp(masses*.99,min=1.)/0.055)
    sorted_row_center,permutation=torch.sort(old_center,dim=-1)
    max_center=torch.gather(max_center,-1,permutation)
    shifted=sorted_row_center.view(-1,_ROWS//_GROUP,_GROUP)[...,-1:]
    allowed=max_center.view_as(sorted_row_center).view(-1,_ROWS//_GROUP,_GROUP).amin(-1,keepdim=True)
    shareable = shifted <= allowed
    shared = shareable.all(1,keepdim=True) if bank_bits is None else shareable
    flags = shared.int().flatten() if bank_bits is None else (
        shareable.squeeze(-1).int()*bank_bits
    ).sum(-1,dtype=torch.int32)
    row_center = max_center if use_headroom else sorted_row_center
    group_center = allowed if use_headroom else shifted
    centers=torch.where(shared,group_center,row_center.view(-1,_ROWS//_GROUP,_GROUP)).contiguous().view(_REGIONS,-1)
    inverse=torch.empty_like(permutation).scatter_(1,permutation,ranks)
    return (permutation+region_offsets).flatten(),(inverse+region_offsets).int().flatten(),centers,flags


@lru_cache(maxsize=16)
def _identity_plan(device,stream):
    order=torch.arange(_REGIONS*_REGION,dtype=torch.int64,device=device)
    return order,order.int()


def make_compact_plan(maxima,masses,region_offsets,ranks):
    # Compact Attention takes the minimum of 64 sorted rows. It is
    # unchanged by whether the constituent 32-row minima are broadcast.
    _, permutation = torch.sort(maxima + 3. * _LN2, dim=-1)
    upper = maxima + torch.log((masses * .99).clamp_min(1.) / .055)
    centers = torch.gather(upper, -1, permutation)
    inverse = torch.empty_like(permutation).scatter_(1, permutation, ranks)
    return (permutation+region_offsets).flatten(), (inverse+region_offsets).int().flatten(), centers, None


@lru_cache(maxsize=4)
def calibration_resources(device):
    root=Path(__file__).resolve().parent
    lut=torch.frombuffer(bytearray((root/"exp-table.dat").read_bytes()),dtype=torch.float32).to(device)
    if (root / "p800_pv_lut.hpp").is_file():
        # Second table only for EW_FP16. The interleaved table has 512 even
        # slots followed by 512 odd slots. Clamp overflow to trigger the guard.
        t = torch.arange(1024, dtype=torch.float64) / 32.0 - 20.8125
        alt = t.exp().clamp_max(65504.).half().view(512, 2).T.contiguous()
        assert lut.numel() == 1024
        lut = torch.cat((lut, alt.view(torch.float32).flatten().to(device)))
    return SdnnKernel("cohort_calibrate",root/"cohort_calibrate.xpubin"),lut


@lru_cache(maxsize=4)
def pipelined_calibration(device):
    source = Path(__file__).with_name("cohort_calibrate_pipeline.xpubin")
    return SdnnKernel("cohort_calibrate_pipeline2", source)


@lru_cache(maxsize=4)
def causal_calibration(device):
    root=Path(__file__).resolve().parent
    query = torch.arange(192).view(3,2,1,32)
    key = torch.arange(192).view(1,1,192,1)
    masks = torch.where(key <= query, 0.0, -1.e10).to(device)
    return SdnnKernel("cohort_calibrate_causal",root/"cohort_calibrate_causal.xpubin"), masks


def prefix_sample_indices(count):
    if count == 192:
        return torch.arange(192)
    rest = count - 16
    return torch.cat((torch.arange(16), 16 + torch.arange(rest) * 175 // (rest - 1)))


@lru_cache(maxsize=8)
def sampled_causal_calibration(device, count, load_binary=True):
    symbol = f"cohort_calibrate_sample{count}"
    root = Path(__file__).resolve().parent
    q_index = torch.arange(192).view(3, 2, 1, 32)
    k_index = prefix_sample_indices(count).view(1, 1, count, 1)
    masks = torch.where(k_index <= q_index, 0.0, -1.e10).to(device)
    return (SdnnKernel(symbol, root / (symbol + ".xpubin")) if load_binary else None), masks


@lru_cache(maxsize=8)
def peak_only_calibration(device, count):
    symbol = f"cohort_calibrate_peak{count}"
    root = Path(__file__).resolve().parent
    _, masks = sampled_causal_calibration(device,count,load_binary=False)
    return SdnnKernel(symbol,root/(symbol+".xpubin")),masks


@lru_cache(maxsize=1)
def prefix_calibration():
    name="px_sample_pipe"
    return SdnnKernel(name,Path(__file__).with_name(name+".xpubin"))


def compact_sample_count(context):
    return PEAK_ONLY_SAMPLE_BY_CONTEXT.get(context,PREFIX_SAMPLE_KEYS if context==8192 else HISTORY_SAMPLE_KEYS)


@lru_cache(maxsize=2)
def direct_query_calibration(peak_only):
    mode = "peak" if peak_only else "sample"
    symbol = f"cohort_calibrate_{mode}64_direct"
    return SdnnKernel(symbol, Path(__file__).resolve().parent / (symbol + ".xpubin"))


@lru_cache(maxsize=4)
def token_major_indices(device):
    physical, _, _ = layout_indices(device)
    return (physical % 8192)*32 + physical // 8192


@lru_cache(maxsize=32)
def _immutable_indices(device, stream, ctx, nq, count, visible, columns):
    # No page IDs or token values here. Reuse only shape-based indices and
    # positions on the same device/stream. The compact plan needs no bank_bits.
    selected = prefix_sample_indices(count)
    known = selected if visible else sample_indices(ctx,nq).index_select(0,selected)
    offsets = torch.arange(4,dtype=torch.int64)[:,None]*ctx
    selector = (offsets+known[None,:]).flatten().to(device)
    positions = (layout_indices(device)[0] % columns).float()+1. if columns else None
    return selector,positions


@lru_cache(maxsize=64)
def _head_layout(device, stream, permutation, token_major):
    # One row address per query. All pages, values and activations remain
    # request-local. Reuse only a static permutation on the same stream.
    assert sorted(permutation)==list(range(32))
    assert all(i//8==h//8 for i,h in enumerate(permutation))
    order=torch.arange(262144).view(16,4,8,8,64).transpose(2,3).reshape(16,32,8,64)
    forward=order[:,list(permutation)].reshape(-1)
    inverse=torch.empty(262144,dtype=torch.int32)
    inverse[forward]=torch.arange(262144,dtype=torch.int32)
    forward=forward.to(device)
    idx=layout_indices(device)[0].index_select(0,forward)
    gather=token_major_indices(device).index_select(0,forward) if token_major else idx
    return forward,inverse.to(device),idx,gather


def prepare_cohort(q,k,v,qs,ks,subgroup=False,with_positions=False,sample_only=False,compact_plan=False,relative_positions=False,refine_peak=True,layer=None,pair_plan=None):
    device=q.device
    vector_buckets = USE_VECTOR_BUCKETS and compact_plan
    program,lut=calibration_resources(device)
    use_visible_prefix = USE_VISIBLE_PREFIX and k.size(1) == q.size(1)
    extra = ()
    clusters = 12
    sample_count = compact_sample_count(k.size(1)) if compact_plan else 192
    lanes = PREFIX_SAMPLE_LANES
    peak_only=compact_plan and k.size(1) in PEAK_ONLY_SAMPLE_BY_CONTEXT
    if peak_only:
        program,mask_bank=peak_only_calibration(device,sample_count)
        extra=(mask_bank,lanes,int(use_visible_prefix))
        clusters=4*lanes
    elif sample_count != 192:
        program, mask_bank = sampled_causal_calibration(device, sample_count)
        extra = (mask_bank, lanes, int(use_visible_prefix))
        clusters = 4 * lanes
    elif use_visible_prefix:
        program, mask_bank = causal_calibration(device)
        extra = (mask_bank,)
    native_index,offsets,ranks=layout_indices(device)
    shape=(_REGIONS,_REGION)
    bank_bits = None
    if subgroup and not compact_plan:
        bank_bits=torch.tensor([1 << i for i in range(_ROWS//_GROUP)],device=device,dtype=torch.int32)
    assert q.shape==(32,8192,128) and k.shape[:1]==(4,)
    stream = torch.cuda.current_stream(device).cuda_stream
    selector, positions = _immutable_indices(
        device, stream, k.size(1), q.size(1), sample_count, use_visible_prefix,
        (64 if relative_positions or pair_plan else 512) if with_positions else 0)
    use_token_major = not q.is_contiguous() and q.transpose(0,1).is_contiguous()
    gather_index = token_major_indices(device) if use_token_major else native_index
    context = k.size(1)
    if pair_plan:
        assert context in (24576,32768) and compact_plan and sample_count==192
        assert not refine_peak and with_positions and direct_heads(layer,HEAD_ROWS)
        direct,back,native_index,gather_index=_head_layout(device,stream,pair_plan[0],use_token_major)
    use_pipeline = (
        os.environ.get("FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE") == "1"
        and compact_plan and not peak_only and sample_count == 192
        and context in (24576, 32768)
    )
    if use_pipeline:
        program = pipelined_calibration(device)
    direct_query = (context in DIRECT_QUERY_CONTEXTS and use_token_major and compact_plan
                    and sample_count == 64 and (peak_only or use_visible_prefix))
    if PREFIX_SAMPLE and context in (8192,16384) and compact_plan:
        assert sample_count == 64 and (peak_only or use_visible_prefix)
        assert not pair_plan and not use_pipeline and len(extra)==3
        direct_query = PREFIX_SAMPLE == 2
        if direct_query:
            assert use_token_major
        extra = (*extra, int(direct_query), int(peak_only))
        program = prefix_calibration()
    elif direct_query:
        program = direct_query_calibration(peak_only)

    def query_rows(value):
        return value.transpose(0,1).flatten(0,1) if use_token_major else value.flatten(0,1)

    source_q=query_rows(q) if direct_query else query_rows(q).index_select(0,gather_index)
    # Never use the bounded permutation on an intact-head or long plan.
    short_io = pv_features.PREFIX_IO & 3 if context in (8192,16384) else 0
    if short_io:
        assert direct_query and compact_plan and vector_buckets and not pair_plan and with_positions
        from backends.kunlun_p800.portable_runtime import _count

    def scale_order():
        if short_io & 1:
            assert qs.is_contiguous() and qs.shape==(32,8192)
            # Same order as layout_indices(). The last dimension stays contiguous.
            return qs.view(4,8,16,8,64).permute(2,0,3,1,4).contiguous().view(-1)
        return qs.flatten().index_select(0,native_index)

    source_s=scale_order()*160000.
    if short_io & 1:
        _count("prefill_scale_layout",8192)
    dense_ks=ks[...,None].expand(-1,-1,32).contiguous() if not sample_only else None
    sample_k=k.flatten(0,1).index_select(0,selector)
    scale_rows=ks.flatten().index_select(0,selector)
    sample_ks=scale_rows[:,None].expand(-1,32).contiguous()
    value=v if sample_only else v.half()
    maxima=torch.empty(shape,device=device)
    masses=torch.full_like(maxima,PEAK_MASS_MULTIPLIER) if peak_only else torch.empty_like(maxima)

    def calibrate():
        program(source_q,source_s,sample_k,sample_ks,lut,maxima,masses,*extra,clusters=clusters,cores=8)
        if RECENT and compact_plan and refine_peak:
            from pv_recent import refine
            refine(source_q,k,source_s,ks,maxima,RECENT,RECENT_BIAS,token_major=direct_query)
        if use_pipeline:
            PIPELINED_CALIBRATION_CALLS[context] = PIPELINED_CALIBRATION_CALLS.get(context, 0) + 1
        if direct_query:
            DIRECT_QUERY_LAUNCHES[context] = DIRECT_QUERY_LAUNCHES.get(context, 0) + 1

    # The unpacked calibration region already contains eight 64-query
    # heads in sequence. Only use this special case for historical K640.
    intact_heads=compact_plan and context in (24576,32768) and not direct_query and direct_heads(layer, HEAD_ROWS)
    if context in DIAGNOSTIC_SHORT_HEADS:
        assert context in (8192,16384) and not pair_plan and not direct_query and compact_plan and with_positions
        intact_heads=True
    if intact_heads and not pair_plan:
        direct,back=_identity_plan(device,stream)

    def compute(prepare=False):
        if prepare:
            if not direct_query:
                torch.index_select(query_rows(q),0,gather_index,out=source_q)
            torch.mul(scale_order(),160000.,out=source_s)
            torch.index_select(k.flatten(0,1),0,selector,out=sample_k)
            torch.index_select(ks.flatten(),0,selector,out=scale_rows)
            sample_ks.copy_(scale_rows[:,None].expand_as(sample_ks))
            if not sample_only:
                dense_ks.copy_(ks[...,None].expand_as(dense_ks))
                value.copy_(v)
        calibrate()
        if not use_visible_prefix and k.size(1) == q.size(1):
            # Anchor the early groups to the first key, which every row can see.
            first_queries = q.view(4,8,8192,128)[:,:,:192,:].float()
            first_key = k[:,0,:].float().view(4,1,128,1)
            logits = (first_queries @ first_key).squeeze(-1)
            logits = logits * qs.view(4,8,8192)[:,:,:192]
            logits = logits * ks[:,0,None,None]
            packed = logits.view(4,8,3,64).permute(0,2,1,3).reshape(4,3,512)
            maxima.view(16,4,8,512)[0,:,:3,:].copy_(packed)
            masses.view(16,4,8,512)[0,:,:3,:].fill_(1.0)
        if compact_plan:
            assert subgroup and with_positions and sample_only
            if intact_heads:
                centers=maxima+torch.log((masses*.99).clamp_min(1.)/.055)
                owner().forward=direct
                return source_q,source_s,dense_ks,value,centers,None,back,positions
            if short_io & 2:
                from cohort_buckets import bucket_rows
                from regroup_local import regroup
                ordered,inverse,upper=bucket_rows(maxima,masses,256,vector=True)
                address,scales,centers,pos=regroup(ordered,source_s,upper)
                owner().forward=ordered.to(torch.int64)
                qrows=source_q.index_select(0,address.long())
                _count("prefill_local_regroup",8192)
                return qrows,scales,dense_ks,value,centers,None,inverse,pos
            if vector_buckets:
                from cohort_buckets import bucket_cohorts
                indices,inverse,centers,flags=bucket_cohorts(maxima,masses,256,vector=True)
            else:
                indices,inverse,centers,flags=make_compact_plan(maxima,masses,offsets,ranks)
        else:
            indices,inverse,centers,flags=make_region_plan(maxima,masses,offsets,ranks,bank_bits,use_headroom=with_positions)
        # Avoid retaining Q, KV and the inverse map until cyclic GC.
        owner().forward = indices
        query_indices = gather_index.index_select(0,indices) if direct_query else indices
        result = (
            source_q.index_select(0,query_indices),source_s.index_select(0,indices),
            dense_ks,value,centers,flags,inverse
        )
        return (*result, positions.index_select(0,indices)) if with_positions else result

    owner = ref(compute)
    compute.calibrate = calibrate
    return compute, maxima, masses
