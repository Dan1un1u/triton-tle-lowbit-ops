"""Store the FP32-accumulated PV tile as BF16 for the Vector epilogue."""
from hashlib import sha256
from pathlib import Path
import re


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def verified_text(path, checksum):
    raw = Path(path).read_bytes()
    assert sha256(raw).hexdigest() == checksum
    return raw.decode()


ir = verified_text("/physical/wide-bf16.mlir", "e98091ae4c11c00fb93b6d2d2e905f31d12d40399d50c856c6fb4935b02a1466")
original = "fixpipe_nz2nd_float_to_float_4d_to_2d"
packed = "flagos_write_pv_bf16"
call = f"func.call @{original}(%cast_34, %cast_35, %c0_i64, %c0_i64, %false, %c0_i8)"
ir = replace_once(ir, call, call.replace(original, packed))
decl, = re.findall(r"^  func.func private @" + original + r"\([^\n]+\n", ir, flags=re.M)
ir = replace_once(ir, decl, decl + decl.replace(original, packed))
ir = replace_once(ir,
    "    %ep_row = arith.index_cast %53 : index to i64\n"
    "    %ep_source = arith.muli %ep_row, %c128_i64 : i64\n",
    "    %ep_task_row = arith.index_cast %51 : index to i64\n"
    "    %ep_task_pv = arith.muli %ep_task_row, %c128_i64 : i64\n"
    "    %ep_pair_words = arith.constant 4096 : i64\n"
    "    %ep_half_pv = arith.muli %47, %ep_pair_words : i64\n"
    "    %ep_source = arith.addi %ep_task_pv, %ep_half_pv : i64\n",
)
Path("/result/wide-bf16.mlir").write_text(ir)

ep = verified_text("/guard52/prefill_epilogue.cce", "cb18395d239d6d6fa42fea430aaa811cbe0dea78aa99ec16582e089cc5e2b97d")
ep = replace_once(ep,
    "copy_gm_to_ubuf(values, numerator->aligned + numerator->offset,\n"
    "                        0, 1, elements * sizeof(float) / block_bytes, 0, 0);",
    "copy_gm_to_ubuf(out, reinterpret_cast<__gm__ uint16_t *>(numerator->aligned + numerator->offset),\n"
    "                        0, 1, elements * sizeof(uint16_t) / block_bytes, 0, 0);",
)
ep = replace_once(ep, "        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);\n",
    "        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);\n"
    "        vconv_bf162f32(values, reinterpret_cast<__ubuf__ __bf16 *>(out),\n"
    "                       elements / float_lanes, 1, 1, 8, 4);\n"
    "        pipe_barrier(PIPE_V);\n",
)
Path("/result/prefill_epilogue.cce").write_text(ep)
