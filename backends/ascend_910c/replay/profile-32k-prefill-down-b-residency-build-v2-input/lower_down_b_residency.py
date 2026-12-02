"""Bundle neighboring M tiles, optionally retaining their three B tiles in L1."""

import argparse
from hashlib import sha256
from pathlib import Path
from prepare_run import replace_line

PIN="0e08324ebf7823c311fd8db5d5cb76a0ceb2fbe9b5371b4b0ed0343837523871"
AIV="  func.func @grouped_live_mix_aiv("
CORES="%arg13"
B4=4

def reorder(source, total, row_count, row, column):
    old=(f"      {row} = arith.remsi %arg16, {row_count} : i32\n"
         f"      {column} = arith.divsi %arg16, {row_count} : i32")
    new=f"""      %bundle_size = arith.constant {B4} : i32
      %bundle_width = arith.muli {CORES}, %bundle_size : i32
      %bundle_rem = arith.remsi %arg16, %bundle_width : i32
      %bundle_start = arith.subi %arg16, %bundle_rem : i32
      %bundle_end = arith.addi %bundle_start, %bundle_width : i32
      %bundle_complete = arith.cmpi sle, %bundle_end, {total} : i32
      %bundle_core = arith.remsi %bundle_rem, {CORES} : i32
      %bundle_subiteration = arith.divsi %bundle_rem, {CORES} : i32
      %bundle_core_bias = arith.muli %bundle_core, %bundle_size : i32
      %bundle_local = arith.addi %bundle_core_bias, %bundle_subiteration : i32
      %bundle_remapped = arith.addi %bundle_start, %bundle_local : i32
      %bundle_tile = arith.select %bundle_complete, %bundle_remapped, %arg16 : i32
      {row} = arith.remsi %bundle_tile, {row_count} : i32
      {column} = arith.divsi %bundle_tile, {row_count} : i32"""
    return replace_line(source,old,new)

def retain_b(cube):
    cube=replace_line(cube,
        "    scf.for %arg16 = %4 to %6 step %arg13  : i32 {",
        "    %empty_weight_key = arith.constant -1 : i32\n"
        "    %final_weight_key = scf.for %arg16 = %4 to %6 step %arg13 "
        "iter_args(%previous_weight_key = %empty_weight_key) -> (i32) : i32 {")
    cube=replace_line(cube,"      %21 = arith.muli %20, %c3_i32 : i32",
        "      %21 = arith.muli %20, %c3_i32 : i32\n"
        "      %weight_needs_load = arith.cmpi ne, %21, %previous_weight_key : i32")
    cube=replace_line(cube,"        %40 = hivm.hir.pointer_cast(%c16384_i64) :",
        "        %weight_k_offset = arith.muli %arg17, %c32768_i32 : i32\n"
        "        %weight_k_i64 = arith.extui %weight_k_offset : i32 to i64\n"
        "        %weight_scratch = arith.addi %c16384_i64, %weight_k_i64 : i64\n"
        "        %40 = hivm.hir.pointer_cast(%weight_scratch) :")
    load=cube.index("        %cast_9 = memref.cast %reinterpret_cast_8")
    boundary=cube.index("        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]",load)
    block=cube[load:boundary]
    assert block.count("func.call @nd2nz_int8_t") == 1
    guarded=("        scf.if %weight_needs_load {\n"
             + "".join("  " + line for line in block.splitlines(keepends=True))
             + "        }\n")
    cube=cube[:load]+guarded+cube[boundary:]
    return replace_line(cube,
        "      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0 ffts_base_addr = %arg0\n    }",
        "      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0 ffts_base_addr = %arg0\n"
        "      scf.yield %21 : i32\n    }")

def variants(raw):
    assert sha256(raw).hexdigest()==PIN
    cube,vector=raw.decode().split(AIV)
    cube=reorder(cube,"%6","%5","%7","%8")
    vector=reorder(vector,"%9","%8","%10","%11")
    return {"bundle":cube+AIV+vector, "resident":retain_b(cube)+AIV+vector}

if __name__=="__main__":
    opt=argparse.ArgumentParser()
    opt.add_argument("source",type=Path)
    opt.add_argument("destination",type=Path)
    args=opt.parse_args()
    for name,source in variants(args.source.read_bytes()).items():
        (args.destination/(name+".mlir")).write_text(source,encoding="utf-8")
