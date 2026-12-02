"""Issue the first score-ready event before producing the second page of a pair."""
import argparse
from hashlib import sha256
from pathlib import Path


BASE_IR = "4af984804c95e4360ca7f19a1ca9c54c3409746464f57cb9b3315cbcd684c691"
AIV = "  func.func @token_prefill_carried_mix_aiv("
SET = "hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>]"
WAIT = "hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>]"


def events(indent, selector, yes, no, operation, suffix=""):
    return (
        f"{indent}scf.if {selector} {{\n"
        f"{indent}  {operation} flag = {yes}{suffix}\n"
        f"{indent}}} else {{\n"
        f"{indent}  {operation} flag = {no}{suffix}\n"
        f"{indent}}}\n"
    )


def after_fixpipe(cube, site, code):
    compact = [line for line in cube.splitlines(keepends=True) if
               "func.call @flagos_qk_deq_k_f16(" in line and f"%kdeq_scratch_{site})" in line]
    assert len(compact) == 1, site
    return cube.replace(compact[0], compact[0] + code, 1)


def transform(source):
    cube, vector = source.split(AIV, 1)
    assert "%qk_page_even" not in source and "%qk_page_odd" not in source
    cube_head = "    %qk_unit_flag = arith.constant 3 : i8\n"
    new_flags = (
        "    %qk_page_even = arith.constant 6 : i64\n"
        "    %qk_page_odd = arith.constant 7 : i64\n"
    )
    assert cube.count(cube_head) == 1
    cube = cube.replace(cube_head, cube_head + new_flags, 1)
    tail = " ffts_base_addr = %arg0"
    cube = after_fixpipe(cube, 0, f"      {SET} flag = %qk_page_even{tail}\n")
    cube = after_fixpipe(cube, 2, f"        {SET} flag = %qk_page_odd{tail}\n")
    assert cube.count("%122 = arith.andi %90, %c1_i32 : i32") == 1
    cube = after_fixpipe(
        cube, 4, "          %qk_early_even = arith.cmpi eq, %122, %c0_i32 : i32\n"
        + events("          ", "%qk_early_even", "%qk_page_even", "%qk_page_odd", SET, tail)
    )
    anchor = "    %0 = hivm.hir.get_block_idx -> i64\n"
    assert vector.count(anchor) == 1
    vector = vector.replace(anchor, new_flags + anchor, 1)
    old_waits = events("      ", "%64", "%c4_i64", "%c5_i64", WAIT)
    assert vector.count(old_waits) == 1
    vector = vector.replace(
        old_waits, events("      ", "%64", "%qk_page_even", "%qk_page_odd", WAIT), 1,
    )
    # Always consume the second event, including a missing physical page.
    second_page = "      %92 = scf.if %82 -> (memref<64x128xf32, #hivm.address_space<ub>>) {\n"
    assert vector.count(second_page) == 1
    vector = vector.replace(second_page, old_waits + second_page, 1)
    return cube + AIV + vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_IR
    args.output.write_bytes(transform(raw.decode("utf-8")).encode("utf-8"))


if __name__ == "__main__":
    main()
