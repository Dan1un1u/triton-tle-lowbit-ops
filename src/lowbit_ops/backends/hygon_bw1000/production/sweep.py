"""Compare graph timings for BW1000 W8A8 specialization experiments."""

import argparse
import json
import re
from pathlib import Path

import torch
import triton

from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, FP16, paired, validate
from lowbit_ops.backends.hygon_bw1000.row_quant import encode_o_projection
from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
from lowbit_ops.ops.attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv
from lowbit_ops.validation.reference import attention_reference, relative_l2
from lowbit_ops.quantization.tensors import QuantizedRows, quantize_rows
from lowbit_ops.ops.gemm.kernels import scaled_int8_gemm
from lowbit_ops.ops.gemm.gpu import _scaled_gemm


def kernel_stats(name, before):
    cache = Path("/work/triton-cache")
    result = []
    for asm in sorted(cache.glob(f"*/{name}.amdgcn")):
        if str(asm) in before:
            continue
        source = asm.read_text()
        res = {"key": asm.parent.name}
        for key in ("vgpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size"):
            match = re.search(r"\." + key + r":\s*(\d+)", source)
            res[key] = int(match[1]) if match else None
        res["int8_mmac"] = len(re.findall(r"\bv_mmac_i32_\w+", source))
        res["fp16_mmac"] = len(re.findall(r"\bv_mmac_f32_\w+", source))
        res["lds_ops"] = len(re.findall(r"\bds_(?:read|write|bpermute)\w*", source))
        res["waitcnt"] = len(re.findall(r"\bs_waitcnt\b", source))
        result.append(res)
    return result


def row_quantization():
    generator = torch.Generator().manual_seed(7510)
    host = torch.randn((8192, 4096), generator=generator, dtype=torch.bfloat16)
    host[:3].zero_()
    host[1, :5] = torch.tensor([127, 2.5, 1.5, -2.5, -1.5])
    host[2, :5] = torch.tensor([254, -7, 5, 7, -5])
    results = {}
    for name, data in (("decode", host[82:83]), ("prefill", host)):
        x = data.to(DEVICE)

        def common():
            ref = quantize_rows(x)
            return ref.codes, ref.scales

        def fused(warps):
            y = encode_o_projection(x, num_warps=warps)
            return y.codes, y.scales

        functions = {"common": common, **{f"w{w}": lambda w=w: fused(w) for w in (4, 8, 16)}}
        timing, out = paired(functions, burst=64 if len(x) == 1 else 4, rounds=9)
        independent = quantize_rows(data)
        ref_codes, ref_scales = out["common"]
        checks = {}
        for key, (codes, scales) in out.items():
            mismatch = (codes != ref_codes).sum().item()
            max_scale_delta = (scales - ref_scales).abs().max().item()
            decoded = codes.cpu().float() * scales.cpu()[:, None]
            expected = independent.codes.float() * independent.scales[:, None]
            l2 = validate("O quantization " + key, decoded, expected)
            checks[key] = dict(l2=l2, code_mismatches=mismatch, scale_max_abs_delta=max_scale_delta)
            if mismatch or max_scale_delta:
                print("ROW_QUANT_GPU_MISMATCH", name, key, checks[key], flush=True)
        results[name] = dict(timing, checks=checks, shape=list(x.shape))
    return results


def attention_configs():
    return [
        ("common_q32k64", {}),
        ("packed_q64k64", dict(block_queries=64, query_head_group=8)),
        ("packed_q128k64", dict(block_queries=128, query_head_group=8, num_warps=8)),
        ("stage_q32k64", dict(prefill_layout="staged")),
        ("stage_q64k64", dict(prefill_layout="staged", block_queries=64, query_head_group=8)),
        ("stage_q64k128", dict(prefill_layout="staged", block_queries=64, block_keys=128,
                               query_head_group=8, prefill_value_tiled=True)),
        ("stage_q64k128_with_causal_tail", dict(prefill_layout="staged", block_queries=64, block_keys=128,
                                                query_head_group=8, prefill_value_tiled=True,
                                                prefill_split_causal=True)),
        ("stage_q64k128_v_row_major", dict(prefill_layout="staged", block_queries=64, block_keys=128,
                                           query_head_group=8, prefill_row_major_value=True)),
        ("stage_q128k128", dict(prefill_layout="staged", block_queries=128, block_keys=128,
                                 query_head_group=8, prefill_value_tiled=True, num_warps=8)),
        ("stage_q64k128_two_stages", dict(prefill_layout="staged", block_queries=64, block_keys=128,
                                          query_head_group=8, prefill_value_tiled=True, num_stages=2)),
        ("stage_q64k256", dict(prefill_layout="staged", block_queries=64, block_keys=256,
                               query_head_group=8, prefill_value_tiled=True, num_warps=8)),
        ("reverse_q64k128", dict(prefill_layout="staged-reverse", block_queries=64, block_keys=128,
                                 query_head_group=8, prefill_value_tiled=True)),
    ]


def attention(replay_path=None):
    from vllm_hcu.v1.attention.backends.fa_utils import get_flash_attn_version, vllm_flash_attn_varlen_func

    queries, keys, heads, kv_heads, page, dim = 8192, 32768, 32, 4, 64, 128
    pages = keys // page
    generator = torch.Generator().manual_seed(4872)
    if replay_path is None:
        q, k, v = (torch.randn(shape, generator=generator).half() for shape in
                   ((queries, heads, dim), (keys, kv_heads, dim), (keys, kv_heads, dim)))
    else:
        q, k, v = torch.load(replay_path, map_location="cpu", weights_only=True)["qkv"]
        # The standalone contract compares both arms at their FP16 boundary.
        q, k, v = q.half(), k.half(), v.half()
    dq, dk, dv = (x.to(DEVICE) for x in (q, k, v))
    table = torch.arange(pages - 1, -1, -1, device=DEVICE, dtype=torch.int32)[None, :]
    slots = (table.T * page + torch.arange(page, device=DEVICE, dtype=torch.int32)).reshape(-1).long()
    length = torch.tensor([keys], device=DEVICE, dtype=torch.int32)
    qoffs = torch.tensor([0, queries], device=DEVICE, dtype=torch.int32)
    fp_k = torch.empty((pages, kv_heads, page, dim), device=DEVICE, dtype=FP16)
    fp_v = torch.empty((pages, kv_heads, dim, page), device=DEVICE, dtype=FP16)
    pc, pv = allocate_paged_kv(pages, page, kv_heads, dim, dim, bits=8, device=DEVICE)
    native, ours = torch.empty_like(dq), torch.empty_like(dq)
    ones = torch.ones(1, device=DEVICE, dtype=torch.float32)
    history = keys - queries

    def write_floats(key, value, offsets):
        torch.ops.hcu_ops.reshape_and_cache(key, value, fp_k, fp_v, offsets, "auto", ones, ones)

    write_floats(dk[:history], dv[:history], slots[:history])
    write_paged_kv(dk[:history], dv[:history], slots[:history], pc, pv)
    version = get_flash_attn_version(head_size=dim)

    def vendor():
        write_floats(dk[history:], dv[history:], slots[history:])
        vllm_flash_attn_varlen_func(
            q=dq, k=fp_k, v=fp_v, out=native, cu_seqlens_q=qoffs, max_seqlen_q=queries, seqused_k=length,
            max_seqlen_k=keys, softmax_scale=dim**-0.5, causal=True, alibi_slopes=None, window_size=[-1, -1],
            block_table=table, softcap=0.0, scheduler_metadata=None, fa_version=version,
            q_descale=None, k_descale=ones, v_descale=ones, s_aux=None, is_prefix_cache=True,
        )
        return native

    points = [0, 7, 63, 64, queries // 2, queries - 1]
    q_heads = torch.tensor([0, 1, 7, 8, 16, 31])
    kv_ids = q_heads // (heads // kv_heads)
    kq, vq = [quantize_rows(buffer[:, kv_ids].permute(1, 0, 2).unsqueeze(0).contiguous()) for buffer in (k, v)]
    qq = quantize_rows(q[points][:, q_heads].permute(1, 0, 2).unsqueeze(0).contiguous())
    refs = {}
    def reference(tile, staged):
        if (tile, staged) not in refs:
            result = []
            for i, point in enumerate(points):
                single = QuantizedRows(qq.codes[:, :, i:i+1].contiguous(), qq.scales[:, :, i:i+1].contiguous(), dim, 8)
                result.append(attention_reference(
                    single, kq, vq, causal=True, query_start=history + point,
                    block_keys=tile, pv_int8=False, fp16_pv_operands=True, dequantize_value=staged,
                    output_dtype=FP16,
                )[0, :, 0])
            refs[tile, staged] = torch.stack(result)
        return refs[tile, staged]

    results = {}
    anchor = None
    for label, config in attention_configs():
        options = dict(num_stages=1, block_queries=32, block_keys=64)
        options.update(config)

        def candidate():
            write_paged_kv(dk[history:], dv[history:], slots[history:], pc, pv)
            return low_bit_paged_attention(
                quantize_token_heads(dq), pc, pv, table, length, qoffs,
                max_query_len=queries, max_seq_len=keys, out=ours, output_dtype=FP16,
                pv_int8=False, use_tuned_tile=False, **options,
            )

        before = set(map(str, Path("/work/triton-cache").glob("*/_attention.amdgcn")))
        try:
            timing, output = paired({"fp16": vendor, "candidate": candidate}, burst=2, rounds=5)
            actual = output["candidate"]
            observed = actual[points][:, q_heads.to(DEVICE)]
            staged = config.get("prefill_layout", "default") != "default"
            l2 = validate(label, observed, reference(options["block_keys"], staged))
            if anchor is None:
                anchor = actual.clone()
            cross = relative_l2(actual, anchor)
            result = dict(timing, config=options, l2=l2, l2_to_common=cross,
                          speedup=timing["median_us"]["fp16"]/timing["median_us"]["candidate"],
                          compiled=kernel_stats("_attention", before))
        except (RuntimeError, ValueError, triton.CompilationError) as error:
            result = {"error": str(error), "config": options}
        results[label] = result
        print("ATTENTION_ARM", label, json.dumps({k:v for k,v in result.items() if k != "samples_us"}), flush=True)
    return dict(shape=[queries, keys, heads, kv_heads, dim, page],
                input="synthetic" if replay_path is None else str(replay_path),
                reference_rows=points, reference_heads=q_heads.tolist(), configs=results)


def gemm():
    m = 8192
    n = k = 2048
    generator = torch.Generator().manual_seed(781)
    a = torch.randint(-76, 77, (m, k), generator=generator, dtype=torch.int8)
    w = torch.randint(-75, 76, (n, k), generator=generator, dtype=torch.int8)
    sa = torch.rand(m, generator=generator) * .012 + .013
    sw = torch.rand(n, generator=generator) * .012 + .013
    activation, weight, row_scale, col_scale = (x.to(DEVICE) for x in (a, w, sa, sw))
    a16, w16 = (a.float()*sa[:, None]).half().to(DEVICE), (w.float()*sw[:, None]).half().to(DEVICE)
    native = torch.empty((m, n), device=DEVICE, dtype=FP16)
    ours = torch.empty_like(native)
    rows = torch.arange(0, m, 127)
    reference = ((a[rows].double() @ w.double().T).float()*sa[rows, None]*sw).half()
    checks = [
        ((64, 64, 64), 4, 2, 1), ((64, 128, 64), 4, 2, 4), ((128, 64, 64), 4, 2, 4),
        ((128, 128, 64), 8, 2, 4), ((128, 128, 128), 8, 2, 4), ((64, 128, 128), 4, 2, 4),
        ((64, 128, 64), 4, 1, 4), ((64, 128, 64), 4, 3, 4),
    ]

    def common():
        return scaled_int8_gemm(activation, weight, row_scale, col_scale, out=ours)

    def vendor():
        return torch.mm(a16, w16.T, out=native)

    results = {}
    for tile, warps, stages, group in [(None, 0, 0, 0), *checks]:
        name = "common" if tile is None else "x".join(map(str,tile)) + f"-w{warps}-s{stages}-g{group}"

        def candidate():
            if tile is None:
                return common()
            bm, bn, bk = tile
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _scaled_gemm[grid](
                activation, weight, row_scale, col_scale, ours, m, n, k,
                *activation.stride(), *weight.stride(), *ours.stride(), bm, bn, bk, False,
                full_tiles=True, group_m=group, num_warps=warps, num_stages=stages, enable_fp_fusion=False,
            )
            return ours

        before = set(map(str, Path("/work/triton-cache").glob("*/_scaled_gemm.amdgcn")))
        try:
            timing, out = paired({"fp16":vendor,"candidate":candidate}, rounds=5)
            l2 = validate(name, out["candidate"].index_select(0, rows.to(DEVICE)), reference)
            result = dict(timing, l2=l2, speedup=timing["median_us"]["fp16"]/timing["median_us"]["candidate"],
                          compiled=kernel_stats("_scaled_gemm", before))
        except (RuntimeError, ValueError, triton.CompilationError) as error:
            result = {"error": str(error)}
        results[name] = result
        print("GEMM_ARM", name, json.dumps({k:v for k,v in result.items() if k != "samples_us"}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ops", nargs="+", choices=("row_quant", "attention", "gemm"))
    parser.add_argument("--out", type=Path, default=Path("/work/sweep.json"))
    parser.add_argument("--attention-replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    target = triton.runtime.driver.active.get_current_target()
    assert target.arch == "gfx936" and torch.cuda.device_count() == 1, target
    operations = {"row_quant": row_quantization, "attention": lambda: attention(args.attention_replay), "gemm": gemm}
    report = dict(target=str(target), torch=torch.__version__, triton=triton.__version__, results={})
    for op in args.ops:
        print("SWEEP_BEGIN", op, flush=True)
        report["results"][op] = operations[op]()
        args.out.write_text(json.dumps(report, indent=2)+"\n")
        print("SWEEP_END", op, flush=True)


if __name__ == "__main__":
    main()
