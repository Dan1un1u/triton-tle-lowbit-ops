"""Hoist the Vector page-validity test out of the paired-page loop."""
import argparse
from hashlib import sha256
from pathlib import Path


VECTOR = "  func.func @token_prefill_carried_mix_aiv("
SOURCES = {
    "fp16": "f0b238ff92ef53e0a0162f8f1c47067ea7459a7783031e0019246d9ec1611b86",
    "bf16": "a5e3ad1ccf3d4566bd52712b4e97b6b4113693537232f01a13e41f350f5a37ea",
}
RESULT_TYPE = "memref<64xf32, #hivm.address_space<ub>>"


def emit_checks():
    return """    %pagefast_index = arith.constant 131 : index
    %pagefast_view = memref.reinterpret_cast %arg8 to offset: [%pagefast_index], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %pagefast_word = memref.load %pagefast_view[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %pagefast_all_valid = arith.cmpi ne, %pagefast_word, %c0_i32 : i32
"""


def transform(source):
    cube, vector = source.split(VECTOR)
    start = vector.index("    %59 = scf.for ")
    end = vector.index("\n    }\n", start) + len("\n    }\n")
    loop = vector[start:end]
    assert f"-> ({RESULT_TYPE})" in loop.splitlines()[0]
    checks_start = loop.index("      %packed_pair = arith.index_cast")
    checks_end = loop.index("      %83 = arith.muli", checks_start)
    checks = loop[checks_start:checks_end]
    assert "%73 = arith.cmpi ne, %packed_has_left" in checks
    assert "%82 = arith.cmpi ne, %packed_has_right" in checks
    dense = loop[:checks_start] + """      %73 = arith.constant true
      %82 = arith.constant true
""" + loop[checks_end:]
    assert "%packed_" not in dense

    def branch(body, suffix):
        renamed = body.replace("%59 = scf.for", f"%pagefast_{suffix} = scf.for")
        indent = "".join("  " + line for line in renamed.splitlines(keepends=True))
        return indent + f"      scf.yield %pagefast_{suffix} : {RESULT_TYPE}\n"

    updated = (emit_checks()
               + f"    %59 = scf.if %pagefast_all_valid -> ({RESULT_TYPE}) {{\n"
               + branch(dense, "dense")
               + "    } else {\n"
               + branch(loop, "masked")
               + "    }\n")
    return cube + VECTOR + vector[:start] + updated + vector[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for mode, digest in SOURCES.items():
        name = f"wide-{mode}.mlir"
        raw = (args.input / name).read_bytes()
        assert sha256(raw).hexdigest() == digest, name
        (args.output / name).write_bytes(transform(raw.decode()).encode())
