"""Store paired probabilities in Cube's NZ layout from the Vector writeback."""
import argparse
from hashlib import sha256
from pathlib import Path
import re


ACTIVE = "7fee74a339c956dbf3deaaead1f7d55b7a2f932a9e5584b458741dc247e2bdcb"
VECTOR = "  func.func @token_prefill_carried_mix_aiv("
GM = "#hivm.address_space<gm>"
L1 = "#hivm.address_space<cbuf>"
UB = "#hivm.address_space<ub>"
PAIR = f"memref<32768xbf16, strided<[1], offset: ?>, {GM}>"
PAIR_VIEW = f"memref<?xbf16, strided<[?], offset: ?>, {GM}>"
CUBE_TILE = f"memref<16x8x16x16xbf16, {L1}>"
CUBE_VIEW = f"memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, {L1}>"
VECTOR_VIEW = f"memref<?x?xbf16, strided<[?, ?], offset: ?>, {UB}>"
LOAD = "flagos_load_probability_nz"
STORE = "flagos_store_probability_nz"


def pair_view(offset, indent):
    return (f"{indent}%packed_prob = memref.reinterpret_cast %arg12 to offset: [{offset}], "
            f"sizes: [32768], strides: [1] : memref<?xbf16, {GM}> to {PAIR}\n"
            f"{indent}%packed_prob_view = memref.cast %packed_prob : {PAIR} to {PAIR_VIEW}\n")


def cube_load(fragment, site, offset, tile, indent):
    start = fragment.index(f"{indent}%prob_{site}_0_l1_offset")
    end = fragment.index(indent + "hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]", start)
    original = fragment[start:end]
    assert original.count("func.call @nd2nz_bfloat16_t(") == 2
    alias = f"%packed_prob_l1_{site}"
    command = (pair_view(offset, indent).replace("%packed_prob", f"%packed_prob_{site}")
               + f"{indent}{alias} = memref.cast {tile} : {CUBE_TILE} to {CUBE_VIEW}\n"
               + f"{indent}func.call @{LOAD}(%packed_prob_{site}_view, {alias}) : ({PAIR_VIEW}, {CUBE_VIEW}) -> ()\n")
    return fragment[:start] + command + fragment[end:]


def vector_writes(fragment):
    for page, names in enumerate((("40", "41", "91", "39"), ("52", "53", "98", "51"))):
        src, old, offset, view = names
        old_call = f"func.call @store_ubuf_to_gm_2d_bfloat16_t(%cast_{src}, %cast_{old}, %c0_i32)"
        pattern = r"^        " + re.escape(old_call) + r" : .*?\n"
        command = f"        func.call @{STORE}(%cast_{src}, %packed_prob_view, %49, %c{page}_i32) : "
        command += f"({VECTOR_VIEW}, {PAIR_VIEW}, i32, i32) -> ()\n"
        if page == 0:
            command = "        %packed_prob_offset = affine.apply #map7()[%46, %84]\n" + pair_view(
                "%packed_prob_offset", "        ") + command
        fragment, count = re.subn(pattern, lambda _: command, fragment, flags=re.M)
        assert count == 2, old_call
        pattern = rf"^        %(?:{offset}|reinterpret_cast_{view}|cast_{old}) = .*?\n"
        fragment, count = re.subn(pattern, "", fragment, flags=re.M)
        assert count == 6, names
    return fragment


def transform(original):
    cube, vector = original.split(VECTOR)
    cube = cube_load(cube, "start", "%47", "%85", "      ")
    cube = cube_load(cube, "loop", "%100", "%101", "        ")
    vector = vector_writes(vector)
    declarations = (
        f"  func.func private @{LOAD}({PAIR_VIEW}, {CUBE_VIEW}) attributes "
        "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}\n"
        f"  func.func private @{STORE}({VECTOR_VIEW}, {PAIR_VIEW}, i32, i32) attributes "
        "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n"
    )
    result = cube + declarations + VECTOR + vector
    for token in ("sync_block_set", "sync_block_wait", "@mma_tile_", "@vexp_1d_float", "pipe_barrier"):
        assert result.count(token) == original.count(token), token
    assert result.count(f"func.call @{LOAD}(") == 2
    assert result.count(f"func.call @{STORE}(") == 4
    return result


def verify_offsets():
    for row in range(128):
        vector = row // 64 * 64
        for column in range(256):
            size = 16
            expected = (column // size * 128 + row) * size + column % size
            actual = ((column // 128 * 8 + column % 128 // size) * 128 + vector) * size
            actual += (row - vector) * size + column % size
            assert actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == ACTIVE
    verify_offsets()
    args.output.write_bytes(transform(raw.decode()).encode())
