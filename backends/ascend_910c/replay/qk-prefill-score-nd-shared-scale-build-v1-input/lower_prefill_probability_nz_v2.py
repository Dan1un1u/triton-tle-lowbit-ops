"""Fold the probability NZ repack into the existing FP32-to-BF16 conversion."""
import argparse
from hashlib import sha256
from pathlib import Path

from lower_prefill_probability_nz import ACTIVE, UB, VECTOR, transform as packed_memory, verify_offsets


def transform(original):
    cube, vector = packed_memory(original).split(VECTOR)
    float_view = f"memref<?xf32, strided<[?], offset: ?>, {UB}>"
    bf_view = f"memref<?xbf16, strided<[?], offset: ?>, {UB}>"
    for src, dst in ((32, 33), (44, 45)):
        old = (f"func.call @vcast_float_to_bfloat16_t_1d_with_mode(%cast_{src}, %cast_{dst}, %c0_i32)"
               f" : ({float_view}, {bf_view}, i32) -> ()")
        new = f"func.call @flagos_cast_probability_nz(%cast_{src}, %cast_{dst}) : ({float_view}, {bf_view}) -> ()"
        assert vector.count(old) == 2
        vector = vector.replace(old, new)
    decl = (f"  func.func private @flagos_cast_probability_nz({float_view}, {bf_view}) attributes "
            "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}\n")
    return cube + decl + VECTOR + vector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == ACTIVE
    verify_offsets()
    args.output.write_bytes(transform(raw.decode()).encode())
