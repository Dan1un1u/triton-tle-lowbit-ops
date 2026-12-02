"""Keep the paired QK/Softmax/PV schedule while reading K from logical C8 NZ."""

from hashlib import sha256
from pathlib import Path
import re
import sys


PINS = {
    "f16": "0f7ebec099b0872a531f842a76acb5f5e396c0074d5c1b9206d204fa5dc3ea31",
    "s8": "bf7844bd2c9d1e15f41ad331a9a2b7925cdc3114a5093bdef914d25b0b49a833",
}
HEAD_BYTES = 512 * 128
PAGE_BYTES = HEAD_BYTES * 2
SUBTILE_BYTES = 128 * 32
SYMBOL = "flagos_load_shared_c8_key"


def rewrite(source):
    start = source.index("  func.func @token_prefill_carried_mix_aic(")
    stop = source.index("  func.func @token_prefill_carried_mix_aiv(", start)
    cube = source[start:stop]
    assert cube.count("@nd2nz_int8_t(") == 7
    lines = cube.splitlines(keepends=True)
    sites = [i for i, line in enumerate(lines) if " = memref.reinterpret_cast %arg4 to offset:" in line]
    assert len(sites) == 6 and "%90 = arith.addi %arg20, %c1_i32 : i32" in cube
    offsets = []
    for tile, index in enumerate(sites):
        line = lines[index]
        indent = line[:len(line) - len(line.lstrip())]
        old_offset = re.search(r"offset: \[(%\w+)\]", line)
        assert old_offset is not None
        src_offset = f"%c8_key_offset_{tile}"
        calculations = []
        if tile == 0:
            for name, value in (("head_bytes", HEAD_BYTES), ("page_bytes", PAGE_BYTES),
                                ("tile_bytes", SUBTILE_BYTES), ("pair_bytes", SUBTILE_BYTES * 2),
                                ("three_tiles", SUBTILE_BYTES * 3), ("two", 2)):
                calculations.append(f"%c8_{name} = arith.constant {value} : index")
            calculations.extend((
                "%c8_head = arith.index_cast %11 : i32 to index",
                "%c8_first = arith.muli %c8_head, %c8_head_bytes : index",
            ))
        base = "%c8_first"
        delta = ("%c0", "%c8_tile_bytes", "%c8_pair_bytes", "%c8_three_tiles")[min(tile, 3)]
        if tile == 4:
            calculations.extend((
                "%c8_pair = arith.index_cast %90 : i32 to index",
                "%c8_page = arith.divui %c8_pair, %c8_two : index",
                "%c8_subpair = arith.remui %c8_pair, %c8_two : index",
                "%c8_page_offset = arith.muli %c8_page, %c8_page_bytes : index",
                "%c8_subpair_offset = arith.muli %c8_subpair, %c8_pair_bytes : index",
                "%c8_page_head = arith.addi %c8_page_offset, %c8_first : index",
                "%c8_next = arith.addi %c8_page_head, %c8_subpair_offset : index",
            ))
        if tile >= 4:
            base, delta = "%c8_next", "%c0" if tile == 4 else "%c8_tile_bytes"
        calculations.append(f"{src_offset} = arith.addi {base}, {delta} : index")
        offsets.append(old_offset[1])
        lines[index] = "".join(indent + item + "\n" for item in calculations) + line.replace(
            "offset: [" + old_offset[1] + "]", "offset: [" + src_offset + "]", 1
        )

    cube = "".join(lines).replace("@nd2nz_int8_t(", "@" + SYMBOL + "(")
    for tile, original in enumerate(offsets):
        source_line = f"%kdeq_key_offset_{tile} = arith.divui {original}, %kdeq_64 : index"
        assert cube.count(source_line) == 1
        cube = cube.replace(source_line, f"%kdeq_key_offset_{tile} = arith.constant 0 : index")
    assert cube.count("@" + SYMBOL + "(") == 7
    assert cube.count("hivm.hir") == source[start:stop].count("hivm.hir")
    return source[:start] + cube + source[stop:]


if __name__ == "__main__":
    mode, source_file, output_file = sys.argv[1:]
    raw = Path(source_file).read_bytes()
    assert sha256(raw).hexdigest() == PINS[mode]
    Path(output_file).write_text(rewrite(raw.decode()), encoding="utf-8")
