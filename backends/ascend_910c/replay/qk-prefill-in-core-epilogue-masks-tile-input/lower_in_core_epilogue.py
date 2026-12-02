"""Bind the final PV write to its Vector consumers and reuse their dead scratch."""
from hashlib import sha256
from pathlib import Path
import sys


SOURCE = "87d9635803022bd124aaf8b13479ab920ca5334a3f0032f2111e0f5a17db6dd0"
VECTOR = "  func.func @token_prefill_carried_mix_aiv("
BASE_GM = "memref<?xf32, #hivm.address_space<gm>>"
GM = "memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>"
TYPE = ", ".join([GM] * 3 + ["i64", "f32", "i32", "i32"])
DRAIN = "    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]\n"
OLD_EPILOGUE = "    %reinterpret_cast_16 = memref.reinterpret_cast %arg13"
SYMBOL = "flagos_prefill_epilogue"


def replace(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def lower(source):
    cube, vector = source.split(VECTOR, 1)
    assert "flag = %prefill_pv_ready" not in source
    before = "    hivm.hir.set_ffts_base_addr %arg0\n"
    cube = replace(cube, before, before + "    %prefill_pv_ready = arith.constant 9 : i64\n")
    tail = cube.index("      func.call @fixpipe_nz2nd_float_to_float_4d_to_2d(")
    end = cube.index("\n", tail) + 1
    cube = (cube[:end] + "      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %prefill_pv_ready ffts_base_addr = %arg0\n"
            + cube[end:])
    cube += (f"  func.func private @{SYMBOL}({TYPE}) attributes "
             "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
    ep = vector.index(OLD_EPILOGUE)
    assert vector.count(OLD_EPILOGUE) == 1 and vector[:ep].endswith(DRAIN)
    assert "%58 = hivm.hir.pointer_cast(%c185088_i64)" in vector[:ep]
    assert "%103 = hivm.hir.pointer_cast(%c185088_i64)" in vector[:ep]
    assert "%59 = scf.for " in vector[:ep]
    remainder = vector[vector.index("    return\n", ep):]
    epilogue = """    hivm.hir.pipe_barrier[<PIPE_ALL>]
    %prefill_pv_ready = arith.constant 9 : i64
    %ep_active = arith.cmpi sgt, %42, %c0_i32 : i32
    scf.if %ep_active {
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %prefill_pv_ready
    }
    %ep_kv_heads_per_group = arith.constant 4 : i32
    %ep_kv_head = arith.divsi %qscale_group, %ep_kv_heads_per_group : i32
    %ep_scale_slot = arith.addi %ep_kv_head, %c128_i32 : i32
    %ep_scale_index = arith.index_cast %ep_scale_slot : i32 to index
    %ep_scale_mem = memref.reinterpret_cast %arg8 to offset: [%ep_scale_index], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_scale_bits = memref.load %ep_scale_mem[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_value_scale = arith.bitcast %ep_scale_bits : i32 to f32
    %ep_first_slot = arith.constant 130 : index
    %ep_first_mem = memref.reinterpret_cast %arg8 to offset: [%ep_first_slot], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_first_page = memref.load %ep_first_mem[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_first_key = arith.muli %ep_first_page, %c128_i32 : i32
    %ep_visible_end = arith.addi %39, %c64_i32 : i32
    %ep_has_key = arith.cmpi slt, %ep_first_key, %ep_visible_end : i32
    %ep_has_key_int = arith.extui %ep_has_key : i1 to i32
    %ep_active_int = arith.extui %ep_active : i1 to i32
    %ep_row = arith.index_cast %53 : index to i64
    %ep_source = arith.muli %ep_row, %c128_i64 : i64
    %ep_first_out = arith.addi %qscale_elements, %qscale_first_head : i32
    %ep_out_elem = arith.muli %ep_first_out, %c128_i32 : i32
    %ep_out = arith.divsi %ep_out_elem, %c2_i32 : i32
    %ep_flag_task_stride = arith.constant 32 : i64
    %ep_flag_sub_stride = arith.constant 16 : i64
    %ep_flag_start = arith.muli %13, %ep_flag_task_stride : i64
    %ep_flag_sub = arith.muli %47, %ep_flag_sub_stride : i64
    %ep_flag = arith.addi %ep_flag_start, %ep_flag_sub : i64
"""
    for name, arg, element_index, index_type, count in (
        ("num", 15, "source", "i64", 8192),
        ("output", 13, "out", "i32", 31872),
        ("flags", 14, "flag", "i64", 16),
    ):
        typed = f"memref<{count}xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>"
        epilogue += (
            f"    %ep_{name}_idx = arith.index_cast %ep_{element_index} : {index_type} to index\n"
            f"    %ep_{name}_view = memref.reinterpret_cast %arg{arg} to offset: [%ep_{name}_idx], "
            f"sizes: [{count}], strides: [1] : {BASE_GM} to {typed}\n"
            f"    %ep_{name}_dyn = memref.cast %ep_{name}_view : {typed} to {GM}\n"
        )
    epilogue += (f"    func.call @{SYMBOL}(%ep_num_dyn, %ep_output_dyn, %ep_flags_dyn, "
                 f"%c185088_i64, %ep_value_scale, %ep_has_key_int, %ep_active_int) : ({TYPE}) -> ()\n"
                 "    hivm.hir.pipe_barrier[<PIPE_ALL>]\n")
    return cube + VECTOR + vector[:ep] + epilogue + remainder


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    raw = source.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE, source
    dest.write_bytes(lower(raw.decode()).encode())
