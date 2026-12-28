"""Complete BF16 output and bounded fallback for the compact P800 Prefill trial."""
from functools import lru_cache
import math
from pathlib import Path

import torch
from weakref import ref
import triton
import triton.language as tl

from cohort_plan_position64 import calibration_resources, compact_sample_count, prepare_cohort
from launch_sdnn import SdnnKernel
from pv_features import pairing, SHORT_SCATTER, LONG_VECTOR, ADAPT_V, FUSED_GAIN, POLICY, layer_number


USE_DENSE_DENOMINATOR = False
USE_CONTIGUOUS_GUARD = False
PACKED_GUARD_CONTEXTS = ()
USE_VECTOR_GUARD = False
RESIDENT_WORKSPACE_CONTEXTS = ()
SHORT_P_SHIFT = 4
SHORT_LONG_FIRST = False
PAIRED_V_CONTEXTS = ()
PAIRED_V_LAUNCHES = {}
PV_NORMALIZE_CONTEXTS = ()
PV_NORMALIZE_LAUNCHES = {}
PERSISTENT_EVENT_CONTEXTS = ()
PERSISTENT_EVENT_LAUNCHES = {}
EARLY_KV_CONTEXTS = ()
EARLY_KV_LAUNCHES = {}
SAMPLE_MASS_COMPENSATION = False
HISTORY_P_EXTRA = 0


@triton.jit
def compact_guard(Mass, Inverse, Upper, Flags, STRIDE:tl.constexpr, COL:tl.constexpr, MIN_MASS:tl.constexpr):
    h=tl.program_id(0)
    window=tl.program_id(1)
    row=tl.arange(0,512)
    physical=window*16384+(h//8)*4096+(row//64)*512+(h%8)*64+row%64
    p=tl.load(Inverse+physical)
    mass=tl.load(Mass+p*STRIDE+COL)
    peak=tl.load(Upper+p//512)
    invalid=~((mass>0.)&(mass<1.e20))
    low=~(mass>=MIN_MASS)
    high=(~((peak>=0.)&(peak<64000.)) & (mass>=64000.))
    bad=low|high|invalid
    bits=(tl.sum(low.to(tl.int32),0)>0).to(tl.int32)
    bits|=(tl.sum(high.to(tl.int32),0)>0).to(tl.int32)<<1
    bits|=(tl.sum(invalid.to(tl.int32),0)>0).to(tl.int32)<<2
    for chunk in tl.static_range(4):
        correction=tl.sum((bad & (row//128==chunk)).to(tl.int32),0)>0
        bits|=correction.to(tl.int32)<<(4+chunk)
    tl.store(Flags+window*32+h,bits)


@triton.jit
def head_guard(Mass, Upper, Forward, Flags, MIN_MASS:tl.constexpr):
    # Grouped physical row order [window, reordered head, 512 queries].
    # Judge the same four 128-token regions as compact_guard.
    pid=tl.program_id(0)
    row=tl.arange(0,512)
    p=pid*512
    address=tl.load(Forward+p).to(tl.int32)
    dest=address//4096*8+(address%512)//64
    mass=tl.load(Mass+p+row)
    peak=tl.load(Upper+pid)
    invalid=~((mass>0.)&(mass<1.e20))
    low=~(mass>=MIN_MASS)
    high=(~((peak>=0.)&(peak<64000.)) & (mass>=64000.))
    bad=low|high|invalid
    bits=(tl.sum(low.to(tl.int32),0)>0).to(tl.int32)
    bits|=(tl.sum(high.to(tl.int32),0)>0).to(tl.int32)<<1
    bits|=(tl.sum(invalid.to(tl.int32),0)>0).to(tl.int32)<<2
    for chunk in tl.static_range(4):
        correction=tl.sum((bad & (row//128==chunk)).to(tl.int32),0)>0
        bits|=correction.to(tl.int32)<<(4+chunk)
    tl.store(Flags+dest,bits)


@triton.jit
def packed_task_validity(Mass, Upper, Flags, MIN_MASS:tl.constexpr):
    task = tl.program_id(0)
    offset = task*512 + tl.arange(0,512)
    mass = tl.load(Mass+offset)
    peak = tl.load(Upper+task)
    low = ~(mass>=MIN_MASS)
    invalid = ~((mass>0.) & (mass<1.e20))
    high = (~((peak>=0.) & (peak<64000.))) & (mass>=64000.)
    bits = low.to(tl.int32) | (high.to(tl.int32)<<1) | (invalid.to(tl.int32)<<2)
    tl.store(Flags+offset,bits)


@triton.jit
def compact_guard_checked(Inverse, RowFlags, Flags):
    h=tl.program_id(0)
    window=tl.program_id(1)
    row=tl.arange(0,512)
    physical=window*16384+(h//8)*4096+(row//64)*512+(h%8)*64+row%64
    p=tl.load(Inverse+physical)
    values=tl.load(RowFlags+p).to(tl.int32)
    bits=(tl.max(values & 1,0)>0).to(tl.int32)
    bits|=(tl.max(values & 2,0)>0).to(tl.int32)<<1
    bits|=(tl.max(values & 4,0)>0).to(tl.int32)<<2
    for chunk in tl.static_range(4):
        correction=tl.max(tl.where(row//128==chunk,values,0),0)>0
        bits|=correction.to(tl.int32)<<(4+chunk)
    tl.store(Flags+window*32+h,bits)


@triton.jit
def compact_output(Augmented, Inverse, Output, WIDTH:tl.constexpr, R:tl.constexpr):
    h=tl.program_id(1)
    window=tl.program_id(2)
    row=tl.program_id(0)*R+tl.arange(0,R)
    channel=tl.arange(0,128)
    physical=window*16384+(h//8)*4096+(row//64)*512+(h%8)*64+row%64
    p=tl.load(Inverse+physical)
    mass=tl.load(Augmented+p*WIDTH+128).to(tl.float32)
    value=tl.load(Augmented+p[:,None]*WIDTH+channel[None,:]).to(tl.float32)
    inverse_mass=1./tl.where((mass>0)&(mass<1.e20),mass,1.)
    offset=((window*512+row[:,None])*32+h)*128+channel[None,:]
    tl.store(Output+offset,value*inverse_mass[:,None])


LONG_EXP_PRESET = False
LONG_EXP_PRESET_LAUNCHES = {}
LONG_TAIL_COST_ORDER = False
LONG_TAIL_COST_LAUNCHES = 0
LONG_KEY_TILE_CONTEXTS = frozenset()
DIRECT_NORMALIZE_MODE = "stock"
DIRECT_NORMALIZE_CALLS = {}
DIRECT_NORMALIZE_CHECKS = {}


def key_tile(context):
    return 512 if context in LONG_KEY_TILE_CONTEXTS else 384



@lru_cache(maxsize=4)
def _native_kernel(symbol, device):
    return SdnnKernel(symbol, Path(__file__).resolve().parent / (symbol + ".xpubin"))


@lru_cache(maxsize=4)
def _static_layout(device, tile, stages):
    columns = torch.cat((
        torch.arange(2 * tile, device=device, dtype=torch.float16)
        .view(1, 2 * tile, 1).expand(3, 2 * tile, 64).reshape(-1),
        torch.full((64,), -1., device=device, dtype=torch.float16),
    ))
    order = torch.arange(stages, device=device, dtype=torch.int32)
    flags = torch.full((stages,), 65535, device=device, dtype=torch.int32)
    token = torch.arange(8192, device=device, dtype=torch.int64)[:, None]
    head = torch.arange(32, device=device, dtype=torch.int64)[None, :]
    index = ((token // 512) * 16384 + (head // 8) * 4096
             + ((token % 512) // 64) * 512 + (head % 8) * 64 + (token % 64)).reshape(-1)
    return columns, order, flags, index


@lru_cache(maxsize=4)
def _long_first_order(device):
    tasks = sorted(range(512), key=lambda task: (task // 32, task % 8), reverse=True)
    return torch.tensor(tasks, device=device, dtype=torch.int32)


COMPACT_PREFILL_K_SCALE = False
WORKSPACE_ALLOCATIONS = []


def _allocate_resident_workspace(device, padded, start, compact_scale=False):
    resident_k = torch.zeros((4,padded,128), device=device, dtype=torch.int8)
    scale_shape = (4, padded) if compact_scale else (4, padded, 64)
    cols = torch.zeros(scale_shape, device=device, dtype=torch.float16)
    vals = torch.zeros((4,padded,160), device=device, dtype=torch.float16)
    vals[:,:,128] = 1.
    tail = torch.zeros((4,padded-start,160), device=device, dtype=torch.float16)
    factor = torch.empty((4,), device=device, dtype=torch.float32)
    return resident_k, cols, vals, tail, factor


@lru_cache(maxsize=8)
def _cached_resident_workspace(device, padded, start, context, stream, worker, compact_scale):
    # Context fixes the range rewritten by prepare_inputs. Calls on different
    # streams or host workers own different staged inputs.
    WORKSPACE_ALLOCATIONS.append([context, padded, start, bool(compact_scale), stream, worker])
    return _allocate_resident_workspace(device, padded, start, compact_scale)


def _resident_workspace(device, padded, start, context, stream, worker):
    compact_scale = COMPACT_PREFILL_K_SCALE and context in (24576, 32768)
    return _cached_resident_workspace(device, padded, start, context, stream, worker, compact_scale)


@lru_cache(maxsize=4)
def _certified_v_steps(device):
    return torch.full((4,),16.,device=device,dtype=torch.float16)


@lru_cache(maxsize=16)
def _budgets(device,policy):
    from pv_features import budget_matrix
    return torch.tensor(budget_matrix(policy),device=device,dtype=torch.float32)


def build_compact(q,k,v,qs,ks,output,guard,symbol,output_rows=32,certified_v_gain=False,prepared_pv=None,*,on_k_reuse=None,refine_peak=None,layer=None,prefix=None,allow_pairing=True):
    assert q.shape==(32,8192,128) and k.size(1) in (8192,16384,24576,32768)
    ctx=k.size(1)
    tile=key_tile(ctx)
    padded=(ctx+tile-1)//tile*tile
    start=(ctx-8192)//tile*tile
    width=160
    shift = SHORT_P_SHIFT if ctx == 8192 else 4 + HISTORY_P_EXTRA
    sample_compensation = math.log(192 / compact_sample_count(ctx)) if SAMPLE_MASS_COMPENSATION and ctx > 8192 else 0.
    exponent_origin = shift * math.log(2.) + sample_compensation
    stages=512
    relative_positions = symbol in ("p800_compact_writeback_relative_mask","p800_compact_writeback_bank_anchor")
    split_mass = relative_positions or symbol in ("p800_compact_split_mass", "p800_compact_writeback_overlap")
    if refine_peak is None:
        from pv_features import RECENT_MASK
        refine_peak = not RECENT_MASK and k.size(1)>8192
    pair_plan=pairing(layer,ctx) if allow_pairing else None
    if pair_plan:
        assert symbol=="p800_compact_writeback_overlap" and LONG_VECTOR
    prepare,_,_=prepare_cohort(q,k,v,qs,ks,subgroup=True,with_positions=True,sample_only=True,
                              compact_plan=split_mass,relative_positions=relative_positions,refine_peak=refine_peak,layer=layer,pair_plan=pair_plan)
    _,lut=calibration_resources(q.device)
    use_exp_preset = (LONG_EXP_PRESET and ctx in (24576, 32768)
                      and symbol == "p800_compact_writeback_overlap")
    native_symbol = "p800_compact_exp_preset" if use_exp_preset else symbol
    native = _native_kernel(native_symbol, q.device)
    static_columns,order,flags,index=_static_layout(q.device,tile,stages)
    order_long_tail = (use_exp_preset and LONG_TAIL_COST_ORDER and ctx == 32768)
    if (SHORT_LONG_FIRST and ctx <= 24576) or order_long_tail:
        order = _long_first_order(q.device)

    low=float(.05*2.**(-shift))
    aug = torch.empty((stages*512, 128 if split_mass else width), device=q.device, dtype=torch.float32)
    dummy = torch.empty((stages*512,1), device=q.device, dtype=torch.float32)
    mass_buffer = dummy if split_mass else aug
    upper=torch.empty((stages,),device=q.device,dtype=torch.float32)
    checked_guard = USE_CONTIGUOUS_GUARD and split_mass and ctx in (8192,16384)
    long_guard = LONG_VECTOR and use_exp_preset and split_mass
    use_packed_guard = checked_guard and ctx in PACKED_GUARD_CONTEXTS
    partial_flags = torch.empty((stages,8),device=q.device,dtype=torch.int32) if use_packed_guard or long_guard else None
    row_flags = torch.empty((stages * 512,),device=q.device,dtype=torch.uint8) if checked_guard and not use_packed_guard else None
    compact_scale = COMPACT_PREFILL_K_SCALE and ctx in (24576, 32768)
    if ctx in RESIDENT_WORKSPACE_CONTEXTS:
        from threading import get_ident

        stream = torch.cuda.current_stream(q.device).cuda_stream
        resident_k,cols,vals,tail,factor = _resident_workspace(q.device,padded,start,ctx,stream,get_ident())
    else:
        resident_k,cols,vals,tail,factor = _allocate_resident_workspace(q.device,padded,start,compact_scale)
    blocks=[(a,min(192,stages-a)) for a in range(0,stages,192)]
    if prepared_pv is not None:
        assert certified_v_gain and split_mass
        if compact_scale and ctx in RESIDENT_WORKSPACE_CONTEXTS:
            assert (vals.data_ptr(), tail.data_ptr()) == tuple(p.data_ptr() for p in prepared_pv)
        vals,tail=prepared_pv
        assert vals.shape==(4,padded,width) and tail.shape==(4,padded-start,width)
    paired_v_staging = prepared_pv is None and ctx in PAIRED_V_CONTEXTS and certified_v_gain
    if paired_v_staging:
        from stage_certified_values import stage_certified_values

    # Integer V gain keeps the auxiliary ones column exact. Use only the
    # prefix present before either of the long chunks. The Decode cache is
    # unchanged. The extra four floats are read once per task on roles 4/6.
    gain_table=factor
    if ADAPT_V and ctx in (24576, 32768):
        gain_table=(torch.empty((12 if POLICY else 8,),device=q.device,dtype=torch.float32)
                    if prefix is None else prefix)
        factor=gain_table[:4]
        if POLICY:
            gain_table[8:].copy_(_budgets(q.device,POLICY)[layer_number(layer)])

    def prepare_inputs(value):
        if prefix is not None:
            assert ADAPT_V and FUSED_GAIN and gain_table is prefix
        elif gain_table is not factor and FUSED_GAIN:
            from pv_gain import estimate_gains
            estimate_gains(value,gain_table[:8])
        elif gain_table is not factor:
            peak=value[:,256:8192].abs().amax(dim=(1,2)).float().clamp_min_(1.e-5)
            gain_table[4:8].copy_((112./peak).floor_().clamp_(1.,127.))
        destination = resident_k[:, :ctx]
        if destination.data_ptr() != k.data_ptr() or destination.stride() != k.stride():
            destination.copy_(k)
        else:
            # A counter-only callback keeps standalone graph tests independent
            # of the vLLM worker import order. Production uses the original audit.
            if on_k_reuse is None:
                from backends.kunlun_p800.portable_runtime import _count
            else:
                _count=on_k_reuse
            _count(f"prefill_k_redundant_copy_elided_{ctx}", 8192)
        if compact_scale:
            cols[:, :ctx].copy_(ks)
        else:
            cols[:, :ctx].copy_(ks[..., None].expand_as(cols[:, :ctx]))
        if prepared_pv is not None:
            factor.copy_(_certified_v_steps(q.device))
            return
        if paired_v_staging:
            assert value.is_contiguous() and value.dtype == torch.bfloat16
            factor.copy_(_certified_v_steps(q.device))
            stage_certified_values(value,vals,tail,ctx,padded,start)
            PAIRED_V_LAUNCHES[ctx] = PAIRED_V_LAUNCHES.get(ctx,0) + 1
            return
        vals[:,:ctx,:128].copy_(value)
        suffix=vals[:,start:,:128]
        if certified_v_gain:
            step = _certified_v_steps(q.device)
            factor.copy_(step)
            torch.mul(suffix,step[:,None,None],out=tail[:,:,:128])
            tail[:,:,128].copy_(step[:,None].expand(-1,padded-start))
            return
        factor.copy_(torch.where(suffix.abs().amax(dim=(1,2))<=4094.,16.,1.))
        half_factor=factor.half()
        torch.mul(suffix,half_factor[:,None,None],out=tail[:,:,:128])
        tail[:,:,128].copy_(half_factor[:,None].expand(-1,padded-start))

    prepare_inputs(v if paired_v_staging or prepared_pv is not None else v.half())

    def ready(prepare=False):
        q16,query_scale,_,value,c,_,inverse,pos=make(prepare)
        bank_anchor=c.view(-1,64).amin(dim=1)+exponent_origin
        center=bank_anchor if symbol=="p800_compact_writeback_bank_anchor" else bank_anchor[:,None].expand(-1,64).contiguous()
        qstep=query_scale.half()
        pos=pos.half()
        if prepare:
            prepare_inputs(value)
        return q16,qstep,center,inverse,pos

    def matrices(args):
        global LONG_TAIL_COST_LAUNCHES
        q16,qstep,center,inverse,pos=args
        persistent = ctx in PERSISTENT_EVENT_CONTEXTS and symbol == "p800_compact_writeback_bank_anchor"
        launch = native
        if persistent:
            assert ctx in (8192,16384) and order.numel() == 512
            PERSISTENT_EVENT_LAUNCHES[ctx] = PERSISTENT_EVENT_LAUNCHES.get(ctx,0) + 1
            if ctx in EARLY_KV_CONTEXTS:
                launch = _native_kernel("p800_critical_early_kv",q.device)
                EARLY_KV_LAUNCHES[ctx] = EARLY_KV_LAUNCHES.get(ctx,0) + 1
            else:
                launch = _native_kernel("p800_persistent_event_banks",q.device)
        launches=((0,192),) if persistent else blocks
        if use_exp_preset:
            LONG_EXP_PRESET_LAUNCHES[ctx] = LONG_EXP_PRESET_LAUNCHES.get(ctx, 0) + len(launches)
        if order_long_tail:
            LONG_TAIL_COST_LAUNCHES += len(launches)
        for lo,count in launches:
            launch(q16,resident_k,vals,qstep,cols,lut,aug,dummy,center,upper,
                   flags,order,0,stages,lo,padded,static_columns,pos,ctx,tail,gain_table,
                   clusters=count,cores=8)

    def ranges(args, *, frozen=False):
        _,_,_,inverse,_=args
        if pair_plan and not frozen:
            from vector_guard_raw import run_head_guard
            run_head_guard(mass_buffer,make.forward,upper,guard,low)
        elif (long_guard and not frozen) or use_packed_guard:
            if long_guard or USE_VECTOR_GUARD:
                from vector_guard_raw import run_vector_guard as range_check
            else:
                from packed_guard_raw import run_packed_guard as range_check

            range_check(mass_buffer, make.forward.to(torch.int32), upper,
                        partial_flags, guard, low)
        elif checked_guard:
            packed_task_validity[(stages,)](mass_buffer,upper,row_flags,low,enable_fp_fusion=False)
            compact_guard_checked[(32,16)](inverse,row_flags,guard,enable_fp_fusion=False)
        else:
            compact_guard[(32,16)](mass_buffer,inverse,upper,guard,1 if split_mass else width,0 if split_mass else 128,low,enable_fp_fusion=False)

    def reorder(args):
        _,_,_,inverse,_=args
        assert not split_mass
        compact_output[(512//output_rows,32,16)](aug,inverse,output,width,output_rows,
                  num_stages=1,isCloseMemoryAsync=True,enable_fp_fusion=False)

    dst=output.view(-1,128)

    native_normalize=ctx in PV_NORMALIZE_CONTEXTS and split_mass
    if native_normalize:
        from compact_normalize import normalize_uncorrected_rows
        native_norm=torch.empty_like(aug,dtype=torch.bfloat16)

    def contiguous_torch(args):
        if native_normalize:
            if (SHORT_SCATTER or ctx in (24576, 32768)) and DIRECT_NORMALIZE_MODE in ("direct", "verify"):
                from normalize_direct_write import normalize_scatter

                forward = make.forward
                rows = dst.size(0)
                assert forward.dtype == torch.int64 and forward.is_contiguous() and forward.numel() == rows
                if DIRECT_NORMALIZE_MODE == "verify":
                    inverse = args[3]
                    ordinal = torch.arange(rows, dtype=inverse.dtype, device=dst.device)
                    assert torch.equal(inverse.index_select(0, forward), ordinal), ctx
                    DIRECT_NORMALIZE_CHECKS[ctx] = DIRECT_NORMALIZE_CHECKS.get(ctx, 0) + 1
                normalize_scatter[(triton.cdiv(rows, 2048),)](
                    aug, dummy, dst.view(torch.int32), forward, rows, 2048, enable_fp_fusion=False)
                DIRECT_NORMALIZE_CALLS[ctx] = DIRECT_NORMALIZE_CALLS.get(ctx, 0) + 1
            else:
                normalize_uncorrected_rows(aug,dummy,native_norm)
                indices=args[3].to(torch.int64).index_select(0,index)
                torch.index_select(native_norm,0,indices,out=dst)
            PV_NORMALIZE_LAUNCHES[ctx] = PV_NORMALIZE_LAUNCHES.get(ctx,0) + 1
            return
        inverse=args[3]
        inverse_flat=inverse.to(torch.int64).index_select(0,index)
        mass = dummy if split_mass else aug[:,128:129]
        if USE_DENSE_DENOMINATOR:
            mass=mass.contiguous()
        safe=torch.where((mass>0)&(mass<1.e20),mass,1.0)
        norm=(aug[:,:128]*safe.reciprocal()).bfloat16()
        torch.index_select(norm,0,inverse_flat,out=dst)

    def run(prepare=False, *, before_normalize=None):
        args=ready(prepare)
        # The executor owns its stages, which in turn own the scratch
        # tensors. Do not keep it alive through its own closure.
        runner = owner()
        runner.shift_reference=(args[2],args[3])
        runner.compact_factor=gain_table
        matrices(args)
        ranges(args)
        # The risk bits and their host handoff depend on the unnormalized
        # partials. They do not consume the final normalized BF16 output.
        if before_normalize is not None:
            before_normalize()
        contiguous_torch(args)

    owner = ref(run)
    run.stages=(ready,matrices,ranges,reorder,contiguous_torch)
    run.fast_tasks=flags
    run.upper=upper
    run.mass_buffer=mass_buffer
    run.target_rows=None
    make=prepare
    run.history_symbol=symbol
    run.p_shift=shift
    return run
