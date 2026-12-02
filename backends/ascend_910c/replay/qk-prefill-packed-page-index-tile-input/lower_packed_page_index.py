"""Replace the two scalar page lookups per pair with one bounded descriptor."""
from hashlib import sha256
from pathlib import Path
import sys


SOURCE = "04300e368744f4a61e123774cb936665e7720dac577e1a0228ac57838a1aa99f"
VECTOR = "  func.func @token_prefill_carried_mix_aiv("
PAGE_LOAD = "memref.reinterpret_cast %arg8 "
INDEX_INIT = "    %0 = hivm.hir.get_block_idx -> i64\n"


def replace_region(source, start, end, replacement):
    assert source.count(start) == 1
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + replacement + source[right:]


def read_word(label, offset, indentation):
    statement = f"""%{label}_descriptor = memref.reinterpret_cast %arg8 to offset: [{offset}], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
%{label}_word = memref.load %{label}_descriptor[%c0] {{markDCacheInvalidatePatternVisited = 0 : i32}} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
"""
    return "".join(indentation + line for line in statement.splitlines(keepends=True))


def cube_pair(label, offset, left, right, pad):
    code = read_word(label, offset, pad)
    return code + "".join(pad + line + "\n" for line in (
        f"%{left} = arith.andi %{label}_word, %packed_page_mask : i32",
        f"%{label}_shifted = arith.shrui %{label}_word, %packed_right_shift : i32",
        f"%{right} = arith.andi %{label}_shifted, %packed_page_mask : i32",
    ))


def add_constants(source, definitions):
    assert source.count(INDEX_INIT) == 1
    return source.replace(INDEX_INIT, definitions + INDEX_INIT)


def transform(source):
    cube, vector = source.split(VECTOR, 1)
    assert cube.count(PAGE_LOAD) == 6 and vector.count(PAGE_LOAD) == 2
    cube = add_constants(cube, """    %packed_page_mask = arith.constant 255 : i32
    %packed_right_shift = arith.constant 8 : i32
    %packed_second_pair = arith.constant 1 : index
""")
    cube = replace_region(cube,
                          "      %reinterpret_cast_4 = memref.reinterpret_cast %arg8",
                          "      %67 = arith.extsi %60",
                          cube_pair("packed_first", "%c0", 60, 66, " " * 6))
    cube = replace_region(cube,
                          "        %87 = affine.apply #map2()[%45]",
                          "        %99 = affine.apply #map4()[%47]",
                          cube_pair("packed_second", "%packed_second_pair", 92, 98, " " * 8))
    cube = replace_region(cube,
                          "          %102 = arith.muli %90, %c2_i32 : i32",
                          "          %122 = arith.andi %90, %c1_i32 : i32",
                          "          %packed_pair = arith.index_cast %90 : i32 to index\n"
                          + cube_pair("packed_next", "%packed_pair", 111, 121, " " * 10))
    vector = add_constants(vector, """    %packed_valid_left = arith.constant 65536 : i32
    %packed_valid_right = arith.constant 131072 : i32
""")
    valid = ("      %packed_pair = arith.index_cast %arg20 : i32 to index\n"
             + read_word("packed_current", "%packed_pair", " " * 6)
             + """      %packed_has_left = arith.andi %packed_current_word, %packed_valid_left : i32
      %73 = arith.cmpi ne, %packed_has_left, %c0_i32 : i32
      %packed_has_right = arith.andi %packed_current_word, %packed_valid_right : i32
      %82 = arith.cmpi ne, %packed_has_right, %c0_i32 : i32
""")
    vector = replace_region(vector,
                            "      %65 = arith.muli %arg20, %c2_i32 : i32",
                            "      %83 = arith.muli %63, %c32768_i32 : i32",
                            valid)
    assert cube.count(PAGE_LOAD) == 3 and vector.count(PAGE_LOAD) == 1
    return cube + VECTOR + vector


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    raw = src.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE, src
    dst.write_bytes(transform(raw.decode()).encode())
