"""Reuse the FP16 query-scale broadcast in the active ND score path."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from lower_prefill_probability_nz_v3 import ACTIVE, UB, VECTOR, transform, verify_offsets
from prepare_e2e_hccl_mode import prepare
from prepare_prefill_wait_bound import template
from prepare_run import HERE, replace_line


BUILD = "qk-prefill-score-nd-shared-scale-build-v1"
REPLAY = "qk-prefill-score-nd-shared-scale-replay-v1"
BASE_BUILD = "qk-prefill-probability-nz-build-v3"
BASE_REPLAY = "qk-prefill-probability-nz-replay-v3"
F16 = f"memref<?xf16, strided<[?], offset: ?>, {UB}>"
TILE = f"memref<?x?xf16, strided<[?, ?], offset: ?>, {UB}>"
BUFFER = f"memref<1024xf16, {UB}>"
ATTRS = " attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n"


def lower(source):
    cube, vector = transform(source).split(VECTOR)
    cast = vector.index("    call @vcast_float_to_half_1d_with_mode(%cast_12, %cast_13, %c0_i32)")
    end = vector.index("\n", cast) + 1
    vector = vector[:end] + f"""    %shared_q_scale_buffer = hivm.hir.pointer_cast(%c49664_i64) : {BUFFER}
    %shared_q_scale = memref.cast %shared_q_scale_buffer : {BUFFER} to {F16}
    hivm.hir.pipe_barrier[<PIPE_V>]
    func.call @flagos_make_nd_qscale(%cast_13, %shared_q_scale) : ({F16}, {F16}) -> ()
""" + vector[end:]
    for pattern in (r"^ +%expand_shape = memref.expand_shape %57 .+\n",
                    r"^ +%108 = hivm.hir.pointer_cast\(%c(?:49664|117504)_i64\).+\n",
                    r"^ +%cast_73 = memref.cast %expand_shape .+\n",
                    r"^ +%cast_75 = memref.cast %108 .+\n"):
        vector, count = re.subn(pattern, "", vector, flags=re.M)
        assert count == 4, (pattern, count)
    vector, count = re.subn(r"^          func.call @vmul_2d_half\(%cast_72, %cast_73, %cast_74, %cast_75\).+\n",
        f"          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : ({TILE}, {TILE}, {F16}) -> ()\n",
        vector, flags=re.M)
    assert count == 4 and vector.count("%c49664_i64") == 2
    new_decls = (f"  func.func private @flagos_make_nd_qscale({F16}, {F16}){ATTRS}"
                 f"  func.func private @flagos_mul_nd_qscale({TILE}, {TILE}, {F16}){ATTRS}")
    return cube + new_decls + VECTOR + vector


CCE = r"""
#if !defined(FLAGOS_CUBE)
extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_make_nd_qscale(
    DeviceView<__ubuf__ uint16_t *, 1> *source,
    DeviceView<__ubuf__ uint16_t *, 1> *destination) {
    vbrcb(destination->aligned + destination->offset, source->aligned + source->offset, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_mul_nd_qscale(
    DeviceView<__ubuf__ __fp16 *, 2> *input,
    DeviceView<__ubuf__ __fp16 *, 2> *output,
    DeviceView<__ubuf__ __fp16 *, 1> *scale) {
    constexpr uint64_t mask = ~uint64_t{0};
    set_vector_mask(mask, mask);
    vmul(output->aligned + output->offset, input->aligned + input->offset,
         scale->aligned + scale->offset, 64, 1, 1, 0, 8, 8, 1);
}
#endif
"""


def build():
    raw = (HERE / "evidence/prefill-active-wide-bf16.mlir").read_bytes()
    assert sha256(raw).hexdigest() == ACTIVE
    verify_offsets()
    lower(raw.decode())
    name = Path(__file__).name
    files = template(BASE_BUILD)
    files[name] = (HERE / name).read_text(encoding="utf-8")
    for dependency in ("lower_prefill_probability_nz_v3.py", "lower_prefill_probability_nz_v2.py",
                       "lower_prefill_probability_nz.py", "prepare_e2e_hccl_mode.py",
                       "prepare_prefill_wait_bound.py", "prepare_probes.py", "prepare_run.py"):
        files.setdefault(dependency, (HERE / dependency).read_text(encoding="utf-8"))
    files["probability_nz_v3.cce"] += CCE
    run = replace_line(files["run.sh"], f"name={BASE_BUILD}", f"name={BUILD}")
    run = replace_line(run, "lower_prefill_probability_nz_v3.py /active/", f"{name} lower /active/")
    subprocess.run(["bash","-n"],input=run,text=True,check=True)
    files["run.sh"] = run
    prepare(BUILD,673,files)


def replay():
    files=template(BASE_REPLAY)
    run=replace_line(files["run.sh"],f"name={BASE_REPLAY}",f"name={REPLAY}")
    run=replace_line(run,f'events="$root/{BASE_BUILD}"',f'events="$root/{BUILD}"')
    files["run.sh"]=run
    key="bench_real_value_schedule.py"
    files[key]=files[key].replace("FLAGOS_PROBABILITY_NZ_V3_","FLAGOS_SCORE_ND_SHARED_SCALE_")
    subprocess.run(["bash","-n"],input=run,text=True,check=True)
    prepare(REPLAY,674,files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("build")
    sub.add_parser("replay")
    lower_args=sub.add_parser("lower")
    lower_args.add_argument("source",type=Path)
    lower_args.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.mode=="lower":
        raw=args.source.read_bytes()
        assert sha256(raw).hexdigest()==ACTIVE
        args.output.write_bytes(lower(raw.decode()).encode())
    else:
        (build if args.mode=="build" else replay)()

