"""Narrow the resident Down accumulator handoff while preserving the tile schedule."""

from hashlib import sha256
from pathlib import Path
import sys

from prepare_run import replace_line

SOURCE = "f27ba4bd5b57ab4053cf7557c889336ea1e7655f0185ae43bd8d9d5520000210"
AIV = "  func.func @grouped_live_mix_aiv("
FIX = "fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d"
LOAD = "load_gm_to_ubuf_1d_int32_t"
CAST = "vcast_int32_t_to_float_1d_with_mode"
NEW_FIX = "flagos_down_deq_f16"
NEW_LOAD = "load_gm_to_ubuf_1d_half"
NEW_CAST = "vcast_half_to_float_1d_with_mode"


def change_line(source, selector, change):
    lines = [line for line in source.splitlines() if selector(line)]
    line, = lines
    return replace_line(source, line, change(line))


def fixed_type(line):
    return line.replace(FIX,NEW_FIX).replace("xi32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>",
                                                "xf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>")


def cast_type(line):
    return line.replace(CAST,NEW_CAST).replace("xi32", "xf16")


def transform(raw):
    assert sha256(raw).hexdigest() == SOURCE
    cube, vector = raw.decode().split(AIV)
    cube = change_line(cube, lambda line:"%view = memref.view %arg2" in line,
                       lambda line:line.replace("128x256xi32","128x256xf16"))
    cube = change_line(cube, lambda line:"%cast_3 = memref.cast %view" in line,
                       lambda line:line.replace("xi32","xf16"))
    cube = change_line(cube, lambda line:"func.call @"+FIX in line, fixed_type)
    cube = change_line(cube, lambda line:"private @"+FIX in line, fixed_type)
    cube = change_line(cube, lambda line:"private @"+LOAD in line,
                       lambda line:line.replace(LOAD,NEW_LOAD).replace("xi32","xf16")
                       .replace("i32, i32, index", "i32, f16, index"))
    cube = change_line(cube, lambda line:"private @"+CAST in line, cast_type)

    vector = replace_line(vector,"    %c0_i64 = arith.constant 0 : i64",
                          "    %c0_i64 = arith.constant 0 : i64\n"
                          "    %half_input_base = arith.constant 73728 : i64\n"
                          "    %half_padding = arith.constant 0.000000e+00 : f16")
    begin = vector.index("      %view = memref.view %arg2")
    end = vector.index("      hivm.hir.sync_block_set",begin)
    source = vector[begin:end].replace("xi32","xf16")
    source = replace_line(source,"%20 = hivm.hir.pointer_cast(%c0_i64)",
                          "%20 = hivm.hir.pointer_cast(%half_input_base)")
    source = change_line(source,lambda line:"func.call @"+LOAD in line,
                         lambda line:line.replace(LOAD,NEW_LOAD)
                         .replace("%c0_i32, %c0_i32, %c0", "%c0_i32, %half_padding, %c0")
                         .replace("i32, i32, index","i32, f16, index"))
    vector = vector[:begin] + source + vector[end:]
    vector = change_line(vector,lambda line:"%cast_20 = memref.cast %collapse_shape_4" in line,
                         lambda line:line.replace("xi32","xf16"))
    vector = change_line(vector,lambda line:"func.call @"+CAST in line,cast_type)
    assert cube.count(NEW_FIX) == 2 and vector.count(NEW_LOAD) == vector.count(NEW_CAST) == 1
    return cube + AIV + vector


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(transform(Path(sys.argv[1]).read_bytes()),encoding="utf-8")
