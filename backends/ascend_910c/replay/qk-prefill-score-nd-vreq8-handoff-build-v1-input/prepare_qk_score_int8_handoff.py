"""Keep the serving prefill schedule, changing the QK score handoff to INT8."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys


BASE = "qk-prefill-score-nd-shared-scale-build-v1"
RUN = "qk-prefill-score-nd-vreq8-handoff-build-v1"
MLIR_PIN = "0f7ebec099b0872a531f842a76acb5f5e396c0074d5c1b9206d204fa5dc3ea31"
BINARY_PIN = "07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1"
GM = "#hivm.address_space<gm>"
UB = "#hivm.address_space<ub>"
I8_GM = f"memref<?x?xi8, strided<[?, ?], offset: ?>, {GM}>"
I8_UB = f"memref<?xi8, strided<[?], offset: ?>, {UB}>"
FP16_UB = f"memref<?x?xf16, strided<[?, ?], offset: ?>, {UB}>"
LOAD = "flagos_load_score_nd_s8"
CAST = "flagos_cast_score_nd_s8"

VECTOR = r'''
extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_load_score_nd_s8(
    DeviceView<__gm__ int8_t *, 2> *from,
    DeviceView<__ubuf__ int8_t *, 1> *to) {
    constexpr int blocks = 64 * 128 / 32;
    copy_gm_to_ubuf(to->aligned + to->offset, from->aligned + from->offset, 0, 1, blocks, 0, 0);
}

extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_cast_score_nd_s8(
    DeviceView<__ubuf__ int8_t *, 1> *from,
    DeviceView<__ubuf__ __fp16 *, 2> *to) {
    constexpr int repeat_count = 64;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vconv_s82f16(to->aligned + to->offset, from->aligned + from->offset,
                repeat_count, 1, 1, 8, 4);
}
'''


def lower(path, dest):
    source = path.read_bytes()
    assert sha256(source).hexdigest() == MLIR_PIN
    aiv_start = "  func.func @token_prefill_carried_mix_aiv"
    aic, aiv = source.decode().split(aiv_start)
    argument = f"%arg11: memref<?xf16, {GM}>"
    assert aic.count(argument) == aiv.count(argument) == 1
    aic, aiv = (part.replace(argument, argument.replace("xf16", "xi8")) for part in (aic, aiv))

    def score_store(line):
        if ('%arg11 to offset:' in line or
                ('memref.cast %reinterpret_cast_' in line and f'memref<128x128xf16, strided<[128, 1], offset: ?>, {GM}>' in line)):
            return line.replace('xf16', 'xi8')
        if '@flagos_qk_deq_k_f16' in line:
            return line.replace('deq_k_f16', 'deq_k_s8').replace('xf16', 'xi8')
        return line

    aic = '\n'.join(map(score_store, aic.splitlines())) + '\n'
    attrs = ('{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, '
             'llvm.emit_c_interface, memref.enable_ptr_interface = false}')
    aic += f"  func.func private @{LOAD}({I8_GM}, {I8_UB}) attributes {attrs}\n"
    aic += f"  func.func private @{CAST}({I8_UB}, {FP16_UB}) attributes {attrs}\n"
    assert '%score_scratch_addr' not in aiv
    scale = "%cst_1 = arith.constant 5.65685415 : f32"
    assert aiv.count(scale) == 1
    aiv = aiv.replace(scale, scale.replace('5.65685415', '11.3137083') +
                       "\n    %score_scratch_addr = arith.constant 187392 : i64")
    aiv = re.sub(r"(%reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset:[^\n]*)",
                 lambda match: match[0].replace('xf16', 'xi8'), aiv)
    original_load = re.compile(
        r"(?P<indent> +)%collapse_shape_68 = memref.collapse_shape %reinterpret_cast_67[^\n]*\n"
        r" +%collapse_shape_69 = [^\n]*\n"
        r" +(?P<ready>hivm.hir.wait_flag\[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID[01]>\])\n"
        r" +%cast_70 = [^\n]*\n"
        r" +%cast_71 = [^\n]*\n"
        r" +func.call @load_gm_to_ubuf_1d_half[^\n]*"
    )
    static_gm = f"memref<64x128xi8, strided<[128, 1], offset: ?>, {GM}>"
    static_ub = f"memref<8192xi8, {UB}>"
    load = (
        f"%score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : {static_ub}\n"
        f"%score_src = memref.cast %reinterpret_cast_67 : {static_gm} to {I8_GM}\n"
        f"%score_dst = memref.cast %score_raw : {static_ub} to {I8_UB}\n"
        "{old_ready}\n"
        "hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]\n"
        f"func.call @{LOAD}(%score_src, %score_dst) : ({I8_GM}, {I8_UB}) -> ()"
    )
    aiv, n = original_load.subn(lambda m: m["indent"] + load.format(old_ready=m["ready"]).replace('\n', '\n' + m["indent"]), aiv)
    assert n == 4, n
    consumer = re.compile(r"(?P<indent> +)(?=func.call @flagos_mul_nd_qscale\(%cast_72,)")
    cast = (f"func.call @{CAST}(%score_dst, %cast_72) : ({I8_UB}, {FP16_UB}) -> ()\n"
            "hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]\n"
            "hivm.hir.pipe_barrier[<PIPE_V>]\n")
    aiv, n = consumer.subn(lambda m: m["indent"] + cast.replace('\n', '\n' + m["indent"]), aiv)
    assert n == 4, n
    # Keep the original double-buffer waits and fence only the shared INT8 tile.
    assert aiv.count("hivm.hir.set_ffts_base_addr %arg0") == aiv.count("\n    return\n") == 1
    aiv = aiv.replace("hivm.hir.set_ffts_base_addr %arg0",
                      "hivm.hir.set_ffts_base_addr %arg0\n"
                      "    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]")
    aiv = aiv.replace("\n    hivm.hir.pipe_barrier[<PIPE_ALL>]\n    return",
                      "\n    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]"
                      "\n    hivm.hir.pipe_barrier[<PIPE_ALL>]\n    return")
    changed = aic + aiv_start + aiv
    assert changed.count('@flagos_qk_deq_k_s8') == 8
    assert changed.count('reinterpret_cast %arg11') == 10
    dest.write_text(changed, encoding='utf-8')


def prepare_build():
    from prepare_e2e_hccl_mode import prepare
    from prepare_prefill_wait_bound import template
    from prepare_run import replace_line

    here = Path(__file__).resolve().parent
    lower(here / "evidence/prefill-active-shared-scale-32k.mlir", here / "prefill-score-vreq8-local-check.mlir")
    staged = (here.parent / "qk-prefill-k-scale-staged-input/deq_k_scale.cce").read_text()
    odd = (here.parent / "qk-prefill-scale-slot-reuse-input/odd_scale_slot.cce").read_text()
    marker = 'extern "C" [aicore] __attribute__((always_inline))'
    view = staged[:staged.index(marker)]
    cube = view + '\n'.join(code[code.rindex(marker):] for code in (staged, odd))
    assert cube.count('QuantMode_t::VDEQF16') == 2
    cube = (cube.replace('QuantMode_t::VDEQF16', 'QuantMode_t::VREQ8')
            .replace('flagos_qk_deq_k_f16', 'flagos_qk_deq_k_s8')
            .replace('DeviceView<__gm__ __fp16 *, 2>', 'DeviceView<__gm__ int8_t *, 2>'))
    files = template(BASE)
    runner = replace_line(files["run.sh"], f"name={BASE}", f"name={RUN}")
    runner = replace_line(runner, 'image=local/flagos-qwen3-int8:ascend-flagtree-2507',
        f'''accepted="$root/{BASE}"
test "$(cat "$accepted/exit-status")" = 0
sha256sum --strict --quiet -c <<HASHES
{MLIR_PIN}  $accepted/probability_nz.mlir
{BINARY_PIN}  $accepted/probability_nz.o
HASHES
image=local/flagos-qwen3-int8:ascend-flagtree-2507''')
    runner = replace_line(runner, '-v "$active:/active:ro"', '-v "$active:/active:ro" -v "$accepted:/accepted:ro"')
    runner = replace_line(runner,
        '    python3 /variant/prepare_prefill_score_nd_shared_scale.py lower /active/wide-bf16.mlir "/result/$variant.mlir"',
        '''    python3 /variant/prepare_qk_score_int8_handoff.py lower /accepted/probability_nz.mlir "/result/$variant.mlir"
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
        -emit-llvm -c /variant/score_cube.cce -o /result/score_cube.bc
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -emit-llvm -c /variant/score_vector.cce -o /result/score_vector.bc''')
    runner = replace_line(runner,
        '        -o "/result/$variant" >"/result/$variant.log" 2>&1',
        '        --link-aicore-bitcode=/result/score_cube.bc --link-aicore-bitcode=/result/score_vector.bc \\\n'
        '        -o "/result/$variant" >"/result/$variant.log" 2>&1')
    runner = replace_line(runner, '    ! cmp -s "/result/$variant.o" /active/wide-bf16.o',
        '    ! cmp -s "/result/$variant.o" /accepted/probability_nz.o')
    runner = replace_line(runner, 'store_probability_nz.bc > result-sha256.txt',
        'store_probability_nz.bc score_cube.bc score_vector.bc > result-sha256.txt')
    files["run.sh"] = runner
    files[Path(__file__).name] = here.joinpath(Path(__file__).name).read_text()
    files["score_cube.cce"] = cube
    files["score_vector.cce"] = view + VECTOR
    subprocess.run(["bash", "-n"], input=runner, text=True, check=True)
    prepare(RUN, 1021, files)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "lower":
        lower(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        prepare_build()
