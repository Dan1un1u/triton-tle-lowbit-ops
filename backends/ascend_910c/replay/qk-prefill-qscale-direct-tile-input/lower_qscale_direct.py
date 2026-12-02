"""Read token-major FP32 scales directly into the AIV prelude."""
import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA = "5369ebd3063ce2bb713059f867aed0f449447cb39fa80cefd35b8418646342c5"
AIV = "  func.func @token_prefill_carried_mix_aiv("
GM = "#hivm.address_space<gm>"
UB = "#hivm.address_space<ub>"
GM_DYN = f"memref<?xf32, strided<[?], offset: ?>, {GM}>"
UB_DYN = f"memref<?xf32, strided<[?], offset: ?>, {UB}>"
GM_RAW = f"memref<512xf32, strided<[1], offset: ?>, {GM}>"
UB_RAW = f"memref<512xf32, {UB}>"


def lower(source):
    cube, vector = source.split(AIV, 1)
    first = vector.index("    %reinterpret_cast_6 = memref.reinterpret_cast %arg6 to offset: [%53]")
    last = vector.index("    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]", first)
    assert vector[first:last].count("@load_gm_to_ubuf_1d_float(") == 1
    assert "%38 = arith.andi %36, %37 : i1" in vector
    assert "%c168704_i64 = arith.constant 168704 : i64" in vector
    assert "%c168704_i64) : memref<4096xf32" in vector
    new = f"""    %qscale_heads = arith.constant 16 : i32
    %qscale_subquery = arith.muli %48, %c32_i32 : i32
    %qscale_query_begin = arith.addi %18, %30 : i32
    %qscale_token_begin = arith.addi %qscale_query_begin, %qscale_subquery : i32
    %qscale_token = arith.select %38, %qscale_token_begin, %c0_i32 : i32
    %qscale_elements = arith.muli %qscale_token, %qscale_heads : i32
    %qscale_index = arith.index_cast %qscale_elements : i32 to index
    %qscale_source = memref.reinterpret_cast %arg6 to offset: [%qscale_index], sizes: [512], strides: [1] : memref<?xf32, {GM}> to {GM_RAW}
    %qscale_source_dyn = memref.cast %qscale_source : {GM_RAW} to {GM_DYN}
    %qscale_stage = hivm.hir.pointer_cast(%c168704_i64) : {UB_RAW}
    %qscale_stage_dyn = memref.cast %qscale_stage : {UB_RAW} to {UB_DYN}
    %54 = hivm.hir.pointer_cast(%c33024_i64) : memref<64xf32, {UB}>
    call @load_gm_to_ubuf_1d_float(%qscale_source_dyn, %qscale_stage_dyn, %c0_i32, %cst_2, %c0) : ({GM_DYN}, {UB_DYN}, i32, f32, index) -> ()
"""
    vector = vector[:first] + new + vector[last:]
    sync = "    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]\n    %56 ="
    assert vector.count(sync) == 1
    gather = """    %qscale_group = arith.remsi %3, %c8_i32 : i32
    %qscale_first_head = arith.muli %qscale_group, %c2_i32 : i32
    func.call @flagos_gather_qscale(%c168704_i64, %c33024_i64, %qscale_first_head) : (i64, i64, i32) -> ()
"""
    wait, tail = sync.splitlines(keepends=True)
    vector = vector.replace(sync, wait + gather + tail, 1)
    declaration = ("  func.func private @flagos_gather_qscale(i64, i64, i32)"
                   " attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}\n")
    return cube + declaration + AIV + vector


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_SHA
    args.output.write_bytes(lower(raw.decode()).encode())
