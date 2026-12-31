"""Full independent PyTorch P127 reference; no C++ packed arrays as inputs."""

import math

import torch
from fixtures import encode
from risk import SHARED_PROBE, PAIR_PROBE
from operator_base import distance
from pv_stage import (
    FRONT,
    LOCAL_KV,
    aligned_v,
    centered_fit,
    edge_width,
    exp_mode,
    fp_control,
    isolated,
    k_correction,
    p_levels,
    policy,
    range_factor,
    refit,
    shift_limits,
)
from survey import score_block


from risk import BOUNDED, CODE_MASS, WIDE_LOCAL, WIDE_CENTERED, RECENT_GAIN, RANGE_ALARM


def pv_mass(weights, codes, spacing, left, right, cuts):
    """Restore only integer interiors. Prefix and extended suffix stay exact."""
    restored = weights.clone()
    middle = restored[:, :, left:right]
    middle.copy_((codes.reshape(*spacing.shape[:-1], -1)*spacing).reshape_as(codes))
    for h, cut in cuts:
        if cut < right:
            restored[h, :, cut:right] = weights[h, :, cut:right]
    return restored.sum(-1, keepdim=True)


def mm_parts(codes, values, step, chunk, local_steps=None, *, integer_carry=False, pair_carry=False):
    # Maximum |partial| is 128*255*127, exactly representable in FP32.
    # Do NOT split rounding across individual products in a group.
    h, r, n = codes.shape
    groups = n // chunk
    a = codes.reshape(h, r, groups, chunk).transpose(1, 2).reshape(h * groups, r, chunk)
    b = values.reshape(h * groups, chunk, 128)
    dot = torch.bmm(a, b).view(h, groups, r, 128)
    if pair_carry:
        assert local_steps is None and not integer_carry and chunk == 128
        pairs = groups//2
        parts = dot[:, :2*pairs].int().reshape(h,pairs,2,r,128).sum(2,dtype=torch.int32)
        out = (parts.float()*step[:,:,0:2*pairs:2].transpose(1,2)).sum(1)
        if groups%2:
            out += dot[:,-1] * step[:,:,-1]
        return out
    if integer_carry:
        assert local_steps is None and chunk == 128 and n <= 32768 and n*127**2 < 2**31
        # Each 128-key product is exactly representable in FP32. Sum *as integers*
        # across the group dimension. Restore just once, also for clipped pages.
        if not groups:
            return codes.new_zeros(h,r,128)
        return dot.int().sum(1, dtype=torch.int32).float() * step[:,:,0]
    if local_steps is not None:
        assert local_steps.shape == (h, groups, 1, 128)
        dot = dot * local_steps
    return (dot * step.transpose(1, 2)).sum(1)


def edge_sum(weights, v, chunk):
    w = weights.view(weights.shape[0], 1024, -1, chunk)
    peak = w.amax(-1, keepdim=True).clamp_min_(1e-28)
    narrow = (w * (1024 / peak)).half().float()
    return torch.bmm((narrow * (peak * (1.0 / 1024))).view_as(weights), v.half().float())


def fast_weight(logits, mode):
    # FP32 float code construction. The control and every protected
    # region retain exp2. No integers from the HIP implementation are used.
    if mode in (3,4,5,6):
        if mode in (5,6):
            if mode==5:
                assert float(logits.amin()) > -110.
            raw = (logits/512. + ((126.9424673-16.)/512.+.5)).clamp_(0.,1.)
            # Any value outside the range of normal weights in mode 6
            # is handled by the independent physical-page replay below.
            if mode == 6:
                raw=raw.clamp(.5, .9980468153953552)
            bits = ((raw-.5)*4294967296.).to(torch.int32)
        else:
            raw = (logits/256. + (126.9424673-16.)/256.).clamp_(0.,1.)
            # Produce the mathematical 2^-22 grid without using the
            # kernel's cross-lane bit construction.
            bits = ((raw*4194304.).round()*512.).to(torch.int32)
        if mode in (3,5,6):
            bits[...,1::2] += 128 if mode == 3 else 63
        return bits.view(torch.float32)
    if mode == 2:
        # Exact power-of-two multipliers preserve binary32 rounding.
        mapped = (logits + (126.9424673 - 16.0)).clamp_(0.0, 255.99998)
        return (mapped * 8388608.0).to(torch.int32).view(torch.float32)
    assert mode == 1
    mapped = (logits / 256.0 + (126.9424673 - 16.0) / 256.0).clamp_(0.0, 1.0)
    return (mapped * 2147483520.0).to(torch.int32).view(torch.float32)


def p_grid(peak, levels, variant):
    if variant in (1159, 1160, 1161, 1162):
        # frexp avoids copying the HIP representation or the packed exchange.
        frac, exp = torch.frexp(peak)
        peak = torch.ldexp((torch.floor(frac * 256) + 0.5) / 256., exp)
    if variant in WIDE_LOCAL or variant in WIDE_CENTERED:
        selected = WIDE_LOCAL.get(variant) or WIDE_CENTERED[variant]
        assert levels == 127 and peak.shape[0] == 4
        # Pure reference uses unsigned probabilities. No packed code or
        # integer bias from the HIP implementation enters the reference.
        levels_by_head = peak.new_tensor([255. if h in selected else 127.
                                        for h in range(4)]).view(4,1,1,1)
        return peak * levels_by_head.reciprocal(), levels_by_head / peak
    spacing = peak * (1.0 / levels)
    bits = {1143: 0, 1144: 0, 1145: 1, 1146: 2, 1147: 0, 1148: 3, 1157: 0, 1158: 0, 1162: 0}.get(variant)
    if bits is None:
        return spacing, float(levels) / peak
    # Independent arithmetic construction. 0.5 <= fraction < 1.
    fraction, exponent = torch.frexp(spacing)
    units = torch.ceil(fraction * (2 << bits))
    spacing = torch.ldexp(units, exponent - (bits + 1))
    return spacing, torch.reciprocal(spacing)


def per_head(test, reference):
    """Heads share V in groups of eight but each has its own P."""
    target = reference.float()
    delta = test.float() - target
    axes = (0, 2)
    ratios = torch.sqrt(delta.square().sum(axes) / target.square().sum(axes).clamp(min=1e-30))
    assert ratios.shape == (32,) and torch.isfinite(ratios).all()
    return ratios.tolist()


def reference(
    raw,
    width,
    tail,
    edge,
    correct_scale,
    mode,
    levels=127,
    center_bound=0,
    update=False,
    fp=False,
    shift=(0, 0.0),
    checkpoints=None,
    align=False,
    lead=0,
    headroom=1.0,
    groups_out=None,
    variant=None,
    decomposition=None,
    encoded=None,
    projection=None,
    recent_gain=1.,
    gain_trigger=0,
    gain_usage=None,
    gain_masks=None,
):
    q0, k0, v0 = raw
    if encoded is None:
        q, qs = encode(q0)
        k, ks = encode(k0)
        v, vs = encode(v0)
    else:
        # A separate live audit starts at the physical INT8 Q/K/V boundary.
        # The op check above this boundary still encodes raw Q/K/V itself.
        assert k0 is v0 is None
        (q, qs), (k, ks), (v, vs) = encoded
        for x,scale in encoded:
            assert x.dtype == torch.int8 and scale.dtype == torch.float32
            assert x.shape[-1] == 128 and scale.shape == x.shape[:2]
    ks_exact = ks
    if correct_scale:
        ks = ((ks.view(torch.int32) + 2) & -4).view(torch.float32)
    vf = v.float() * vs[..., None]
    assert bool(lead) == (len(vf) == 8192)
    end = lead or (len(vf) - 8192 if update else 8192)
    history = vf[256:end]
    peak = history.abs().amax(0)
    if center_bound:
        spread = (history - history.mean(0)).abs().amax(0)
        peak = torch.maximum(
            peak if center_bound == 2 else peak / 32, spread * 1.125 if center_bound == 3 else spread
        )
    step = (peak * headroom).clamp_min_(1e-5) * (1.0 / 127.0)
    center = history.mean(0) / step
    if align:
        center = center.round()
    offset = (vf / step - center).transpose(0, 1).contiguous()
    quant = offset.round().clamp_(-127.0, 127.0)
    local_steps = None
    if variant in (1181, 1182, 1183, 1184, 1185) or variant in LOCAL_KV:
        assert width == 128 and not fp and decomposition is None
        block = offset.view(4, -1, 128, 128)
        local_steps = block.abs().amax(2, keepdim=True).clamp_min(1e-5) * (1.0 / 127.0)
        if variant in LOCAL_KV:
            for head in range(4):
                if head not in LOCAL_KV[variant]:
                    local_steps[head].fill_(1.)
        if variant == 1182:
            frac, exp = torch.frexp(local_steps)
            local_steps = torch.ldexp(torch.ceil(frac * 4), exp - 2)
        if variant == 1183:
            local_steps.fill_(1.)
        quant = (block / local_steps).round().clamp_(-127.,127.).view_as(offset)
    if variant in RECENT_GAIN:
        assert recent_gain == 1.
        recent_gain = RECENT_GAIN[variant]
    if variant in RANGE_ALARM:
        assert recent_gain==1. and not gain_trigger
        recent_gain=1.5
        gain_trigger=RANGE_ALARM[variant]
    if gain_trigger:
        assert 0 < gain_trigger < 1<<26 and recent_gain > 1.
    if recent_gain != 1.:
        # The statistics are fitted using [256,end). Expand the representable
        # range only for tokens outside that completed history. No future
        # magnitude contributes to the scale seen at the current position.
        assert update and local_steps is None and not fp and 1.<recent_gain<=2.
        assert width==128 and end%128==0 and shift[0]==-1
        local_steps = offset.new_ones((4, offset.size(1)//128, 1, 128))
        if gain_trigger:
            # Each gain is visible only when the entire group precedes
            # the causal FP edge. OR four producers' 32-key alarms. A
            # single scale works for all channels of the integer MMAC.
            current = offset[:,end:].view(4,-1,4,32*128)
            excess = (torch.floor(current.abs()+.5)-127).clamp_(0,128).to(torch.int32)
            flags = (excess.square().sum(-1) >= gain_trigger).any(-1)
            if gain_usage is not None:
                usable = flags[:,:-tail//128]
                gain_usage.extend((int(usable.sum()),usable.numel()))
            if gain_masks is not None:
                for report in flags[:,:-tail//128].tolist():
                    gain_masks.append(sum(int(b) << (lead//128 + j) for j,b in enumerate(report)))
            growth = torch.where(flags,recent_gain,1.)
            local_steps[:, end//128:] = growth[...,None,None]
            raw = current.view(4,-1,128,128) / growth[...,None,None]
            quant[:,end:] = raw.round().clamp_(-127.,127.).view(4,-1,128)
        else:
            local_steps[:, end//128:] = recent_gain
            quant[:, end:] = (offset[:, end:] / recent_gain).round().clamp_(-127.,127.)
    truth = vf.transpose(0, 1).contiguous()
    base = torch.empty_like(q0, dtype=torch.float32)
    target = torch.empty_like(base)
    mixed = torch.empty_like(base) if mode else base
    physical = torch.empty_like(base) if correct_scale else base
    n = k.size(0)
    cuts = []
    if shift[0]:
        assert update and width in (64, 128)
        recent = offset[:, n - 8192 + lead : n - tail].abs().reshape(4, -1, 32 * 128)
        if shift[0] == -1:
            if recent_gain != 1.:
                assert n-8192+lead==end
                if gain_trigger:
                    per_group = growth[:,:-tail//128]
                    recent = (recent.view(4,-1,4,32*128)/per_group[...,None,None]).view_as(recent)
                else:
                    recent = recent/recent_gain
            lost = (torch.floor(recent + 0.5) - 127).clamp(0, 128).to(torch.int32)
            danger = lost.square().sum(-1) >= shift[1]
        else:
            danger = ((recent > 127.5).sum(-1) >= shift[0]) | (recent.amax(-1) > shift[1])
        for h, mask in enumerate(danger):
            ids = mask.nonzero()
            first = n - 8192 + lead + 32 * int(ids[0, 0]) if ids.numel() else 65536
            if checkpoints is not None:
                checkpoints.append(first)
            if groups_out is not None:
                assert lead and width == 128
                ids = sorted({(lead + 32 * int(i)) // 128 for i in ids.flatten().tolist()})
                groups_out.append(sum(1 << k for k in ids))
                cuts.extend((h, k * 128) for k in ids)
            elif first < 65536:
                cuts.append((h, first // 128 * 128))
    if mode == 6:
        assert variant in BOUNDED and correct_scale and width == 128 and tail == 256
        qmul = qs * (128**-.5*math.log2(math.e))
        q2 = (q.float().square().sum(-1)*qmul*qmul).view(8192,4,8)
        k2 = k.float().square().sum(-1)*ks*ks
    max_log2 = torch.full((), -torch.inf, device=q.device)
    for start in range(0, 8192, 128):
        stop = n - 8192 + start + 128
        idx = torch.arange(start, start + 128, device=q.device)
        logit = score_block(q, qs, k, ks, idx)[:, :, :stop]
        weights = torch.exp2(logit - 16.0)
        if mode:
            before = torch.bmm(weights, truth[:, :stop]) / weights.sum(-1, keepdim=True)
            if start >= lead:
                weights[:, :, 256 : stop - tail] = fast_weight(logit[:, :, 256 : stop - tail], mode)
        for h, cut in cuts:
            if cut < stop - tail:
                finish = cut + 128 if groups_out is not None else stop - tail
                weights[h, :, cut:finish] = torch.exp2(logit[h, :, cut:finish] - 16.0)
        mass = weights.sum(-1, keepdim=True)
        max_log2 = torch.maximum(max_log2, torch.amax(mass))
        if start < lead:
            # No shared statistic is used for these rows, even for the V
            # elements in the same matrix tile as a still-unseen position.
            y = edge_sum(weights.contiguous(), truth[:, :stop], edge) / mass
        else:
            left = 256
            right = stop - tail
            inner = weights[:, :, left:right].contiguous().view(4, 1024, -1, width)
            peak = inner.amax(-1, keepdim=True).clamp_min_(1e-28)
            step_p, gain = p_grid(peak, levels, variant)
            encoded = inner
            if variant in (1165,1166,1167,1169,1170,1171,1172,1173):
                # The mass and group maximum are still based on the original
                # FP32 values. Only the encoder receives midpoint-rounded P.
                frac, exp = torch.frexp(inner)
                encoded = torch.ldexp((torch.floor(frac*256) + .5) / 256., exp)
                encoded.masked_fill_(inner < torch.finfo(torch.float32).tiny, 0.)
            integer_carry = False
            effective = local_steps
            if variant in PAIR_PROBE:
                assert n==32768 and width==128 and levels==127 and local_steps is not None
                assert not fp and groups_out is None
                # Truncation affects only the P0 operand. Its peak, mass and
                # overflow decisions still use the original FP32 weights.
                growth = local_steps[:,left//128:right//128,0,0][:,None,:,None]
                encoded = inner.clone()
                peak = inner.amax(-1,keepdim=True)*growth
                step_p = peak.clamp_min(1.e-28)*(1./127.)
                gain = 127./peak.clamp_min(1.e-28)*growth
                limit = [right]*4
                for h,cut in cuts:
                    limit[h]=min(cut,right)
                for h,stop_at in enumerate(limit):
                    assert left<=stop_at and stop_at%128==0
                    count=(stop_at-left)//128
                    end_pair=count-count%2
                    basis=peak[h,:,:end_pair].reshape(1024,end_pair//2,2)
                    top=basis.amax(-1,keepdim=True).clamp_min(1.e-28)
                    for lane in (0,1):
                        sl=slice(lane,end_pair,2)
                        step_p[h,:,sl]=top*(1./127.)
                        gain[h,:,sl]=(127./top)*growth[h,:,sl]
                    if variant!=1290:
                        w=encoded[h,:,:end_pair:2]
                        w.copy_((w.contiguous().view(torch.int32) & -65536).view(torch.float32))
                    if count%2:
                        last=inner[h,:,end_pair].amax(-1,keepdim=True).clamp_min(1.e-28)
                        step_p[h,:,end_pair]=last*(growth[h,:,end_pair]/127.)
                        gain[h,:,end_pair]=127./last
                effective=None
            if variant in SHARED_PROBE:
                power, integer_carry = SHARED_PROBE[variant]
                assert width == 128 and n == 32768 and local_steps is not None and not fp
                # A widened V step belongs to P before the INT32 dot product.
                # Do not apply it a second time on restoration.
                growth = local_steps[:,left//width:right//width,0,0][:,None,:,None]
                encoded = (inner * (growth * (1 << power))).clamp_(0,1)
                gain = 127.
                step_p = torch.full_like(peak, 2.**(-power)/127.)
                effective = None
            codes = (encoded * gain).round_().view(4, 1024, -1)
            if groups_out is not None:
                for h, cut in cuts:
                    if cut < right:
                        codes[h, :, cut - left : cut + 128 - left] = 0
            mid = (
                edge_sum(weights[:, :, left:right].contiguous(), offset[:, left:right], width)
                if fp
                else mm_parts(codes, quant[:, left:right], step_p, width,
                              None if effective is None else effective[:, left//width:right//width],
                              integer_carry=integer_carry, pair_carry=variant in PAIR_PROBE)
            )
            # In the matched FP arm all groups already use floating PV. The
            # suffix cut affected the exponent above; never requantize the
            # region preceding that cut with mm_parts in this arm.
            for h, cut in cuts:
                if not fp and cut < right:
                    span = slice(h, h + 1)
                    if groups_out is not None:
                        mid[span] += edge_sum(
                            weights[span, :, cut : cut + 128].contiguous(),
                            offset[span, cut : cut + 128],
                            edge,
                        )
                        continue
                    mid[span] = mm_parts(
                        codes[span, :, : cut - left],
                        quant[span, left:cut],
                        step_p[span, :, : ((cut - left) // width)],
                        width,
                        None if effective is None else effective[span, left//width:cut//width],
                        integer_carry=integer_carry, pair_carry=variant in PAIR_PROBE,
                    )
                    mid[span] += edge_sum(
                        weights[span, :, cut:right].contiguous(), offset[span, cut:right], edge
                    )
            if decomposition is not None:
                assert not fp
                decomposition(inner, codes, step_p, offset, quant, step, mass, left, right,
                              cuts, groups_out is not None)
            mid += edge_sum(weights[:, :, :left], offset[:, :left], edge)
            mid += edge_sum(weights[:, :, right:], offset[:, right:stop], edge)
            divisor = mass
            if variant in CODE_MASS:
                assert groups_out is None and not fp
                divisor = pv_mass(weights, codes, step_p, left, right, cuts)
            y = (mid / divisor + center[:, None, :]) * step[:, None, :]
        old = torch.bmm(weights, truth[:, :stop]) / mass
        if mode == 6 and start>=lead:
            # An unsafe query repeats its group of eight heads only. Avoid
            # any future K in this bound or one token can change a prior row.
            cap = k2[256:stop-tail].amax(0)
            unsafe = (q2[start:start+128] * cap[None,:,None] > 236**2).any(-1).T
            active = [stop-tail] * 4
            for h,cut in cuts:
                active[h] = min(active[h],cut)
            replay=[]
            for h,limit in enumerate(active):
                invalid = unsafe[h] & (limit>256)
                if limit>256:
                    m = logit[h,:,256:limit]/512. + ((126.9424673-16.)/512.+.5)
                    outside = ((m<.5)|(m>=.998046875)).any(-1).view(128,8).any(1)
                    invalid = invalid | outside
                replay.append(invalid)
            redo = torch.stack(replay)[:,:,None].expand(-1,-1,8).reshape(4,1024,1)
        if projection is not None and start>=lead:
            assert not fp and groups_out is None and variant not in CODE_MASS
            projection.add(start,left,right,weights,codes,step_p,offset,quant,step,local_steps,
                           cuts,mass,redo if mode==6 else None)
        pairs = [(mixed, old), (target, y)]
        if mode:
            pairs.append((base, before))
        if correct_scale:
            original = score_block(q, qs, k, ks_exact, idx)[:, :, :stop]
            original = torch.exp2(original - 16.0)
            pairs.append((physical, torch.bmm(original, truth[:, :stop]) / original.sum(-1, keepdim=True)))
        if mode == 6 and start>=lead:
            truth_out=pairs[-1][1]
            pairs=[(dest,torch.where(redo,truth_out,item) if dest is target or dest is mixed else item)
                   for dest,item in pairs]
        for out, x in pairs:
            out[start : start + 128].copy_(x.view(4, 128, 8, 128).transpose(0, 1).reshape(128, 32, 128))
    return target.to(q0.dtype), base, physical, mixed, target, math.log2(float(max_log2)) + 16.0


@torch.no_grad()
def check_124(f):
    """Check the actually dispatched FP16-PV control of a protected first layer."""
    assert f.keys == 8192 and f.control_var == 124
    return check_frozen(f)


@torch.no_grad()
def check_frozen(f):
    """Both production 123 and 124 consume two 16-position fragments per step."""
    from quant_attention.reference import attention_reference
    from quant_attention.tensors import quantize_rows

    assert f.control_var == (123 if f.keys == 32768 else 124)
    actual = f.frozen(True).clone()
    assert torch.equal(actual, f.frozen(False)) and torch.isfinite(actual).all()
    qkv = [quantize_rows(x.transpose(0, 1).unsqueeze(0).contiguous(), bits=8) for x in f.raw]
    ref = (
        attention_reference(
            *qkv,
            causal=True,
            query_start=f.keys - 8192,
            pv_int8=False,
            fp16_pv_operands=True,
            dequantize_value=True,
            block_keys=32,
            output_dtype=f.q.dtype,
        )[0]
        .transpose(0, 1)
        .contiguous()
    )
    assert ref.shape == actual.shape
    err = distance(actual, ref)
    assert 0 <= err < 0.01, err
    return err


@torch.no_grad()
def check(f, c):
    _, x, width = policy(c.variant)
    ready = c(False).clone()
    result = c().clone()
    nflags = int(torch.count_nonzero(c.flags))
    assert torch.equal(ready, result) and torch.isfinite(result).all()
    old = f.frozen(True).clone()
    boundaries = []
    groups_out = [] if isolated(c.variant, f.keys) else None
    gain_masks = []
    ref, control, physical, mixed, new, peak = reference(
        f.raw,
        width,
        c.tail,
        edge_width(c.variant),
        k_correction(c.variant),
        exp_mode(c.variant),
        p_levels(c.variant),
        centered_fit(c.variant),
        refit(c.variant),
        fp_control(c.variant),
        shift_limits(c.variant, f.keys),
        boundaries,
        aligned_v(c.variant),
        FRONT[c.variant] if f.keys == 8192 else 0,
        range_factor(c.variant, f.keys),
        groups_out,
        variant=c.variant,gain_masks=gain_masks,
    )
    if c.variant in RANGE_ALARM:
        stored = c.prepared[-1][1032:1040].view(torch.int64).tolist()
        assert stored == gain_masks and len(stored)==4, (stored, gain_masks)
    if groups_out is not None:
        band_words = c.prepared[-1][1032:1040].view(torch.int64).tolist()
        assert band_words == groups_out, (band_words, groups_out)
    if boundaries:
        observed = c.prepared[-1][1028:1032].tolist()
        assert observed == boundaries, (observed, boundaries)
    # Remove one page on the device to force the stable FP16 path. Both
    # paths consume the original dynamic cache, with the same missing page.
    saved = f.table[0, 3].clone()
    f.table[0, 3] = -1
    try:
        missing = c().clone()
        all_flags = int(torch.count_nonzero(c.flags))
        assert all_flags == 4096 * 4 // x, all_flags
        gap = f.frozen(True).clone()
    finally:
        f.table[0, 3] = saved
    assert torch.equal(result, c()) and torch.isfinite(missing).all()
    return dict(
        elements=ref.numel(),
        **(dict(gain_masks=gain_masks) if gain_masks else {}),
        **(dict(shift_position=boundaries) if boundaries else {}),
        **(dict(protected_bands=groups_out) if groups_out is not None else {}),
        same_l2=distance(result, ref),
        algorithm_l2=distance(new, physical),
        scale_l2=distance(control, physical),
        exponent_l2=distance(mixed, control),
        pv_only_l2=distance(new, mixed),
        head_pv_l2=per_head(new, mixed),
        head_same_l2=per_head(result, ref),
        frozen_l2=distance(result, old),
        missing_l2=distance(missing, gap),
        actual_l2=distance(result, physical),
        max_mass_log2=peak,
        missing_waves=all_flags,
        rescued_waves=nflags,
        full_matches_ready=True,
    )
