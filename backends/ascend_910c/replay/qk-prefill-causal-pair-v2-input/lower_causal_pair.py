"""Include the final masked pair in the fixed-anchor prefill accumulation."""
import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA = "5211eb68987f6685c42b0db0c62070db46ee9b115cbc2374076dc89b407cd23d"
AIV = "  func.func @token_prefill_carried_mix_aiv("
MASK_DECL = """  func.func private @flagos_mask_causal_weights(i64, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}
"""


def replace_one(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def mask_after_exp(source, address, page):
    marker = "        scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>\n"
    return replace_one(
        source, marker,
        f"""        scf.if %mask_{page} {{
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mask_causal_weights({address}, %visible_{page}) : (i64, i32) -> ()
        }}
""" + marker,
    )


def transform(source):
    cube, vector = source.split(AIV, 1)
    # Specialization for Q64, length 32,768 and count 8,192. Each tile's
    # visible keys extend into exactly one pair past the old full-pair count.
    cube = replace_one(cube, "%41 = arith.addi %40, %c1_i32 : i32", "%41 = arith.addi %40, %c256_i32 : i32")
    vector = replace_one(vector, "%40 = arith.addi %39, %c1_i32 : i32", "%40 = arith.addi %39, %c256_i32 : i32")
    loop = "    %59 = scf.for %arg20 = %c0_i32 to %42"
    vector = replace_one(vector, loop, """    %query_in_pair = arith.remsi %39, %c256_i32 : i32
    %subblock_first_token = arith.muli %48, %c32_i32 : i32
    %first_token_in_pair = arith.addi %query_in_pair, %subblock_first_token : i32
    %visible_left = arith.addi %first_token_in_pair, %c1_i32 : i32
    %visible_right = arith.subi %visible_left, %c128_i32 : i32
    %partial_left = arith.cmpi slt, %visible_left, %c128_i32 : i32
    %some_right = arith.cmpi sgt, %visible_right, %c0_i32 : i32
    %last_pair = arith.subi %42, %c1_i32 : i32
""" + loop)
    left = "      %85 = scf.if %73"
    vector = replace_one(vector, left, """      %is_tail = arith.cmpi eq, %arg20, %last_pair : i32
      %mask_left = arith.andi %is_tail, %partial_left : i1
      %is_prefix = arith.cmpi ne, %arg20, %last_pair : i32
      %needed_right = arith.ori %is_prefix, %some_right : i1
      %valid_right = arith.andi %82, %needed_right : i1
      %mask_right = arith.andi %is_tail, %some_right : i1
""" + left)
    right = "      %92 = scf.if %82"
    before, after = vector.split(right, 1)
    before = mask_after_exp(before, "%c51712_i64", "left")
    after = mask_after_exp(after, "%c119296_i64", "right")
    return cube + MASK_DECL + AIV + before + "      %92 = scf.if %valid_right" + after


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_SHA
    args.output.write_bytes(transform(raw.decode()).encode())
