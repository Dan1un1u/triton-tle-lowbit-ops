"""Replace only the last AIV tile store of the qualified FlagTree FP32 GEMM."""
from hashlib import sha256
from pathlib import Path

SOURCE = "44884d173e8df9a5cb80e5fecd8e8f7739d5cb047fe632d6dbd22f37a0fa897e"
AIV = "  func.func @grouped_live_mix_aiv("
STORE = "@store_ubuf_to_gm_2d_float"
ATOMIC = "@flagos_mte3_routed_store"
UB_TILE = "memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>"
GM_TILE = "memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>"
GM_IDS = "memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>"
GM_OUT = "memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>"


def rewrite(raw):
    assert sha256(raw).hexdigest() == SOURCE
    log = raw.decode()
    assert log.startswith("// -----// IR Dump After ConvertHIVMToStandard")
    begin = log.index("\n") + 1
    end = log.index("\n}\n", begin) + 3
    aic, aiv = log[begin:end].split(AIV)
    new_args = f"{UB_TILE}, {GM_OUT}, {GM_IDS}, i32, i32, i32"
    new_decl = (f"  func.func private {ATOMIC}({new_args}) attributes "
                "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
    original = f"      func.call {STORE}(%cast_34, %cast_35, %c0_i32) : ({UB_TILE}, {GM_TILE}, i32) -> ()\n"
    assert aic.count("  func.func private " + STORE + "(") == 1 and aiv.count(original) == 1
    assert aiv.count("%arg11: memref<?xi32, #hivm.address_space<gm>>") == 1
    assert aiv.count("%arg11") == 1
    static_ids = "memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>"
    aiv = aiv.replace(original,
        "      %routes_view = memref.reinterpret_cast %arg11 to offset: [%c0], sizes: [1], strides: [1]"
        f" : memref<?xi32, #hivm.address_space<gm>> to {static_ids}\n"
        f"      %routes_ptr = memref.cast %routes_view : {static_ids} to {GM_IDS}\n"
        "      %full_out = memref.reinterpret_cast %arg12 to offset: [%c0], sizes: [1], strides: [1]"
        " : memref<?xf32, #hivm.address_space<gm>> to memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>\n"
        "      %out_ptr = memref.cast %full_out : memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>"
        f" to {GM_OUT}\n"
        "      %first_index = arith.addi %21, %5 : index\n"
        "      %first_row = arith.index_cast %first_index : index to i32\n"
        "      %live_rows = arith.index_cast %29 : index to i32\n"
        f"      func.call {ATOMIC}(%cast_34, %out_ptr, %routes_ptr, %first_row, %16, %live_rows)"
        f" : ({new_args}) -> ()\n")
    return aic + new_decl + AIV + aiv


if __name__ == "__main__":
    Path("/result/atomic.mlir").write_text(rewrite(Path("/lower/lower.log").read_bytes()))
