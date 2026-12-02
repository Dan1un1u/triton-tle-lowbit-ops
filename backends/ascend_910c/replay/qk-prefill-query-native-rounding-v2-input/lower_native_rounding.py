"""Replace the quantization epilogue with the 910C vector nearest-even cast."""
from hashlib import sha256
from pathlib import Path
import sys


LOWERED_SHA = {
    "fp16": "8f675a43f2c84cccd8f69ed73b71966c4efd624bfc019db01ee094179a34e175",
    "bf16": "cbfb89af3cf5000ea153292d93be89c73c0fc0c6055fb0e3c5e7d4778d6d43c1",
}
FLOAT = "memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>"
INT = "memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<ub>>"
TYPES = f"{FLOAT}, {INT}"
CAST = f"    call @vcast_float_to_int32_t_1d_with_mode(%cast_111, %cast_112, %c4_i32) : ({TYPES}, i32) -> ()\n"
INT_BUFFER = """    %52 = hivm.hir.pointer_cast(%c24832_i64) : memref<64x128xi32, #hivm.address_space<ub>>
    %collapse_shape_110 = memref.collapse_shape %52 [[0, 1]] : memref<64x128xi32, #hivm.address_space<ub>> into memref<8192xi32, #hivm.address_space<ub>>
"""


def change(source, simplify):
    assert source.count(CAST) == 1 and source.count(INT_BUFFER) == 1
    symbol = "@flagos_clamp_rne" if simplify else "@flagos_rne"
    old_decl = "  func.func private @vcast_float_to_int32_t_1d_with_mode("
    assert source.count(old_decl) == 1
    decl = (f"  func.func private {symbol}({TYPES}) attributes "
            "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
    source = source.replace(old_decl, decl + old_decl)
    call = f"    call {symbol}(%cast_111, %cast_112) : ({TYPES}) -> ()\n"
    if not simplify:
        assert source.count("    call @vadds_vs_1d_float(") == 2
        source = "".join(line for line in source.splitlines(keepends=True)
                         if "    call @vadds_vs_1d_float(" not in line)
        return source.replace(CAST, call)

    begin = source.index("    %24 = hivm.hir.pointer_cast(%c90624_i64)")
    end = source.index(CAST, begin) + len(CAST)
    replacement = INT_BUFFER + f"""    %quotient = memref.collapse_shape %22 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
    %cast_111 = memref.cast %quotient : memref<8192xf32, #hivm.address_space<ub>> to {FLOAT}
    %cast_112 = memref.cast %collapse_shape_110 : memref<8192xi32, #hivm.address_space<ub>> to {INT}
    hivm.hir.pipe_barrier[<PIPE_V>]
""" + call
    return source[:begin] + replacement + source[end:]


if __name__ == "__main__":
    dtype, pathname, output = sys.argv[1:]
    raw = Path(pathname).read_bytes()
    assert sha256(raw).hexdigest() == LOWERED_SHA[dtype]
    text = raw.decode()
    assert text.startswith("// -----// IR Dump After ConvertHIVMToStandard")
    start = text.index("\n") + 1
    end = text.index("\n}\n", start) + len("\n}\n")
    source = text[start:end]
    for arm, simplify in (("native_rne", False), ("native_clamp", True)):
        (Path(output) / f"{dtype}_{arm}.mlir").write_bytes(change(source, simplify).encode())
