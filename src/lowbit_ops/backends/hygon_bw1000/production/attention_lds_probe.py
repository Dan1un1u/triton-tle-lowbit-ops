"""Isolate the P and V relayouts in the frozen BW1000 Attention compiler output."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def allocation(lines, input_type):
    matching = [
        i for i, line in enumerate(lines)
        if "ttg.local_alloc" in line and f": ({input_type})" in line
    ]
    if len(matching) != 1:
        raise RuntimeError(f"Expected exactly one shared-memory staging for {input_type}")
    i = matching[0]
    store = re.match(r"\s*(%\w+) = ttg\.local_alloc (%\w+) :", lines[i])
    load = re.match(r"\s*(%\w+) = ttg\.local_load (%\w+) : .* -> (tensor<.*?>+)(?: loc\(|$)", lines[i+1])
    if not store or not load or load[2] != store[1]:
        raise RuntimeError("Shared allocation and load no longer use the expected addressing")
    return i, store[2], load[1], load[3]


def direct_probability(lines):
    found = [
        re.search(r"\(tensor<(?:64|128)x64xf16, #mma1>\)", row)
        for row in lines if " = ttg.local_alloc " in row
    ]
    matches = [match[0][1:-1] for match in found if match is not None]
    if len(matches) != 1:
        raise RuntimeError("Expected one FP16 P tile in the INT8 QK accumulator layout")
    ty = matches[0]
    i, weight, fragment, out_ty = allocation(lines, ty)
    lines[i:i+2] = [f"      {fragment} = ttg.convert_layout {weight} : {ty} -> {out_ty}"]


def direct_value(lines):
    i, packed, fragment, out_ty = allocation(lines, "tensor<64x128xf16, #blocked1>")
    if "parent = #mma, kWidth = 4" not in out_ty or "opIdx = 1" not in out_ty:
        raise RuntimeError("PV B-operand layout has changed")
    loader = [
        (j, re.match(r"\s*%\w+ = hcug\.buffer_load (%\w+)\[%\w+\]", line))
        for j, line in enumerate(lines) if f"{packed} = hcug.buffer_load" in line
    ]
    tile_offset = [
        re.search(r"tt\.splat (%\w+) : i32", line)
        for line in lines if line.lstrip().startswith("%v_codes =")
    ]
    loop = [re.search(r"scf\.for (%\w+) =", line) for line in lines if "scf.for" in line]
    if (len(loader) != 1 or not loader[0][1] or len(tile_offset) != 1
            or not tile_offset[0] or len(loop) != 1 or not loop[0]):
        raise RuntimeError("Expected the affine staged V path with one 64-token iteration")
    line, base_ptr = loader[0][0], loader[0][1][1]
    offset, key = tile_offset[0][1], loop[0][1]
    layout = "#direct_v"
    sk = f"#ttg.slice<{{dim = 1, parent = {layout}}}>"
    sd = f"#ttg.slice<{{dim = 0, parent = {layout}}}>"
    k1, d1 = f"tensor<64xi32, {sk}>", f"tensor<128xi32, {sd}>"
    k2, d2 = f"tensor<64x1xi32, {layout}>", f"tensor<1x128xi32, {layout}>"
    tile = f"tensor<64x128xi32, {layout}>"
    lines[i:i+2] = [
        f"      %direct_vk = tt.make_range {{end = 64 : i32, start = 0 : i32}} : {k1}",
        f"      %direct_vd = tt.make_range {{end = 128 : i32, start = 0 : i32}} : {d1}",
        "      %direct_vstride = arith.constant 32768 : i32",
        f"      %direct_vstride_vec = tt.splat %direct_vstride : i32 -> {d1}",
        f"      %direct_vd_offset = arith.muli %direct_vd, %direct_vstride_vec : {d1}",
        f"      %direct_vk_exp = tt.expand_dims %direct_vk {{axis = 1 : i32}} : {k1} -> {k2}",
        f"      %direct_vd_exp = tt.expand_dims %direct_vd_offset {{axis = 0 : i32}} : {d1} -> {d2}",
        f"      %direct_vk_tile = tt.broadcast %direct_vk_exp : {k2} -> {tile}",
        f"      %direct_vd_tile = tt.broadcast %direct_vd_exp : {d2} -> {tile}",
        f"      %direct_vbase = arith.addi {offset}, {key} : i32",
        f"      %direct_vbase_tile = tt.splat %direct_vbase : i32 -> {tile}",
        f"      %direct_vkd_tile = arith.addi %direct_vk_tile, %direct_vd_tile : {tile}",
        f"      %direct_vindex = arith.addi %direct_vbase_tile, %direct_vkd_tile : {tile}",
        f"      {fragment} = hcug.buffer_load {base_ptr}[%direct_vindex] : tensor<64x128xf16, {layout}>",
    ]
    del lines[line]
    start = next(i for i, line in enumerate(lines) if line.startswith("module"))
    lines.insert(start, f"{layout} = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 4}}>")


def patched(text, arm):
    if 'ttg.target = "hip:gfx936"' not in text or "mmacLayout = 1" not in text:
        raise RuntimeError("The captured IR does not target the frozen BW1000 matrix path")
    lines = text.splitlines()
    if arm in ("direct-p", "direct-pv") or arm.startswith(("pv-", "p-lifetime-")):
        direct_probability(lines)
    if arm in ("direct-v", "direct-pv"):
        direct_value(lines)
    if arm.startswith("pv-"):
        modes = {
            "pv-2x2": ("[2, 2]", "false"),
            "pv-1x4": ("[1, 4]", "false"),
            "pv-2x2-transposed": ("[2, 2]", "true"),
            "pv-4x1-transposed": ("[4, 1]", "true"),
        }
        warp_shape, transpose = modes[arm]
        i, = (i for i, line in enumerate(lines) if line.startswith("#mma = #ttg.amd_mfma<"))
        lines[i] = lines[i].replace("warpsPerCTA = [4, 1]", f"warpsPerCTA = {warp_shape}")
        lines[i] = lines[i].replace("isTransposed = false", f"isTransposed = {transpose}")
    if arm.startswith("p-lifetime-"):
        if arm.endswith(("v-first", "both")):
            reorder_v_load(lines)
        if arm.endswith(("release", "both")):
            for shape in ("tensor<128x128xi8, #blocked2>", "tensor<64x128xf16, #blocked1>"):
                close_lifetime(lines, shape)
    return "\n".join(lines) + "\n"


def reorder_v_load(lines):
    i, _, _, ty = allocation(lines, "tensor<64x128xf16, #blocked1>")
    if "opIdx = 1, parent = #mma" not in ty:
        raise RuntimeError("Expected V LDS load to feed the floating PV")
    p, = (j for j, line in enumerate(lines) if "ttg.convert_layout %fp_weight :" in line)
    if p >= i:
        raise RuntimeError("Unexpected P and V operand order")
    move = lines[i:i+2]
    del lines[i:i+2]
    lines[p:p] = move


def close_lifetime(lines, shape):
    i, _, _, _ = allocation(lines, shape)
    alloc = re.match(r"(\s*)(%\w+) = ttg.local_alloc", lines[i])
    load = re.search(r" : (!ttg\.memdesc<[^>]+>) ->", lines[i+1])
    if not alloc or not load or any(re.search(re.escape(alloc[2]) + r"\b", line) for line in lines[i+2:]):
        raise RuntimeError("The shared tensor is still used after its expected last load")
    lines.insert(i+2, f"{alloc[1]}ttg.local_dealloc {alloc[2]} : {load[1]}")


def benchmark(args, arm):
    import torch
    import triton
    from triton._C.libtriton import ir

    from lowbit_ops.backends.hygon_bw1000.production.attention_compiler_probe import apply_compiler_options
    from lowbit_ops.backends.hygon_bw1000.production import sweep

    torch.set_num_threads(4)
    target = triton.runtime.driver.active.get_current_target()
    assert target.arch == "gfx936" and torch.cuda.device_count() == 1
    path = args.out.with_name(f"attention-{arm}.ttgir")
    if arm != "control":
        def hook(_backend, stages, _options, _language, _capability):
            original = stages["ttgir"]

            def update(module, metadata):
                result = original(module, metadata)
                if result.get_entry_func_name() != "_attention":
                    return result
                print("PREFILL_LDS_PATCH", arm, flush=True)
                path.write_text(patched(str(result), arm))
                new = ir.parse_mlir_module(str(path), result.context)
                new.context = result.context
                return new

            stages["ttgir"] = update

        triton.knobs.runtime.add_stages_inspection_hook = hook
    config = dict(prefill_layout="staged", block_queries=128, block_keys=64,
                  query_head_group=8, num_stages=1, num_warps=4, compiler=dict(kpack=2))
    sweep.attention_configs = lambda: iter(((arm, config),))
    sweep.low_bit_paged_attention = apply_compiler_options
    result = sweep.attention(args.replay)
    if arm != "control" and not path.is_file():
        raise RuntimeError("A patched kernel was never compiled")
    files = sorted(Path(os.environ["TRITON_CACHE_DIR"]).glob("*/_attention.amdgcn"))
    if len(files) == 1:
        asm = files[0].read_text()
        result["isa"] = dict(
            matrix_int8=len(re.findall(r"\bv_mmac_i32", asm)),
            matrix_fp16=len(re.findall(r"\bv_mmac_f32", asm)),
            lds_stores=len(re.findall(r"\bds_write", asm)),
            lds_loads=len(re.findall(r"\bds_read", asm)),
            global_loads=len(re.findall(r"\b(?:buffer|global)_load", asm)),
            vector_loads_by_width={width:len(re.findall(rf"\b(?:buffer|global)_load_{width}\b", asm))
                                   for width in ("short", "dword", "dwordx2", "dwordx4")},
            permutes=len(re.findall(r"\bds_bpermute", asm)),
            barriers=len(re.findall(r"\bs_barrier", asm)),
            vgpr=re.findall(r"(?:amdhsa_next_free_vgpr|vgpr_count:)\s*(\d+)", asm)[:2],
            lds_bytes=re.findall(r"amdhsa_group_segment_fixed_size\s+(\d+)", asm)[:1],
        )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm")
    parser.add_argument("--pv-layouts", action="store_true")
    parser.add_argument("--lifetimes", action="store_true")
    args = parser.parse_args()
    if args.arm:
        benchmark(args, args.arm)
        return
    arms = ("control", "direct-p", "direct-v", "direct-pv")
    if args.pv_layouts:
        arms = ("direct-p", "pv-2x2", "pv-1x4", "pv-2x2-transposed", "pv-4x1-transposed")
    if args.lifetimes:
        arms = ("direct-p", "p-lifetime-release", "p-lifetime-v-first", "p-lifetime-both")
    results = {}
    for arm in arms:
        out = args.out.with_name(f"{args.out.stem}-{arm}.json")
        cache = args.out.parent / "attention-lds-cache" / arm
        call = [sys.executable, __file__, "--arm", arm, "--replay", str(args.replay), "--out", str(out)]
        env = dict(os.environ, TRITON_CACHE_DIR=str(cache), TRITON_ALWAYS_COMPILE="1")
        try:
            process = subprocess.run(call, text=True, capture_output=True, env=env, timeout=220)
        except subprocess.TimeoutExpired:
            results[arm] = dict(returncode=124, result=None, stderr="Attention layout probe timed out")
            args.out.write_text(json.dumps(results, indent=2) + "\n")
            continue
        results[arm] = dict(returncode=process.returncode,
                            result=json.loads(out.read_text()) if process.returncode == 0 else None,
                            stderr=process.stderr[-3500:] if process.returncode else None)
        print("ATTENTION_LDS", arm, process.returncode, process.stdout[-1300:], process.stderr[-650:], flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
