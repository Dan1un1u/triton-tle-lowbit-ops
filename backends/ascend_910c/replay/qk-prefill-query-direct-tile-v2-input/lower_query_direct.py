"""Replace only the fixed carried-prefill Q copy."""
import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA = "2f6a23839ec9d4110667619a1199d3c5c6eed07d645a116d5d0be6e72f3dabf2"
LOAD = "@nd2nz_int8_t"
DIRECT_LOAD = "@flagos_load_query_heads"
AIV = "  func.func @token_prefill_carried_mix_aiv("


def declare_loader(source):
    declaration, = [line for line in source.splitlines() if line.startswith(f"  func.func private {LOAD}(")]
    return source.replace(declaration, declaration + "\n" + declaration.replace(LOAD, DIRECT_LOAD), 1)


def lower(source):
    cube, vector = source.split(AIV, 1)
    existing_base = (
        "      %53 = arith.muli %14, %c16384_i64 : i64\n"
        "      %54 = arith.index_cast %53 : i64 to index\n"
    )
    direct_base = (
        "      %query_heads = arith.constant 16 : i32\n"
        "      %query_first = arith.addi %19, %31 : i32\n"
        "      %query_row0 = arith.muli %query_first, %query_heads : i32\n"
        "      %query_row = arith.addi %query_row0, %10 : i32\n"
        "      %query_byte = arith.muli %query_row, %c128_i32 : i32\n"
        "      %raw_query_index = arith.index_cast %query_byte : i32 to index\n"
    )
    assert cube.count(existing_base) == 1
    cube = cube.replace(existing_base, existing_base + direct_base, 1)
    q_offset = "%arg3 to offset: [%54], sizes: [128, 128]"
    assert cube.count(q_offset) == 1
    cube = cube.replace(q_offset, q_offset.replace("%54", "%raw_query_index"), 1)
    assert cube.count("%arg15 to offset: [%54], sizes: [128, 128]") == 1
    load_query = f"func.call {LOAD}(%cast, %cast_3)"
    assert cube.count(load_query) == 1
    cube = cube.replace(load_query, load_query.replace(LOAD, DIRECT_LOAD), 1)
    return declare_loader(cube) + AIV + vector


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_SHA
    args.output.write_bytes(lower(raw.decode()).encode())
