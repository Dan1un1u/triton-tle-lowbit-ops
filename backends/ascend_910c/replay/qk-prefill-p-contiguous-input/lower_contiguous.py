"""Store each P page contiguously and load it into half of the original PV L1 tile."""
import argparse
from hashlib import sha256
from pathlib import Path


BASE_IR = "8ab9240e2b60bd3ccf62ef7a04d53da0d67cdc03d89236b7a1c29a1fe270f3b6"
BASE_PATH = Path("/page-ready-bin/per-page.mlir")
AIV = "  func.func @token_prefill_carried_mix_aiv("
GM = "#hivm.address_space<gm>"
L1 = "#hivm.address_space<cbuf>"
SRC = f"memref<128x128xbf16, strided<[128, 1], offset: ?>, {GM}>"
SRC_DYNAMIC = f"memref<?x?xbf16, strided<[?, ?], offset: ?>, {GM}>"
DST = f"memref<8x8x16x16xbf16, {L1}>"
DST_DYNAMIC = f"memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, {L1}>"


def loads(label, offset, first_l1):
    code = []
    for page in range(2):
        prefix = f"%prob_{label}_{page}"
        if page:
            code.append(f"{prefix}_delta = arith.constant 16384 : index")
            code.append(f"{prefix}_index = arith.addi {offset}, {prefix}_delta : index")
            source_index = prefix + "_index"
        else:
            source_index = offset
        code.extend((
            f"{prefix}_l1_offset = arith.constant {first_l1 + page * 32768} : i64",
            f"{prefix}_gm = memref.reinterpret_cast %arg12 to offset: [{source_index}], sizes: [128, 128], "
            f"strides: [128, 1] : memref<?xbf16, {GM}> to {SRC}",
            f"{prefix}_l1 = hivm.hir.pointer_cast({prefix}_l1_offset) : {DST}",
            f"{prefix}_gm_cast = memref.cast {prefix}_gm : {SRC} to {SRC_DYNAMIC}",
            f"{prefix}_l1_cast = memref.cast {prefix}_l1 : {DST} to {DST_DYNAMIC}",
            f"func.call @nd2nz_bfloat16_t({prefix}_gm_cast, {prefix}_l1_cast)"
            f" : ({SRC_DYNAMIC}, {DST_DYNAMIC}) -> ()",
        ))
    return code


def transform(source):
    aic, aiv = source.split(AIV, 1)
    maps = {
        '#map10 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 256)>':
            '#map10 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128)>',
        '#map12 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 256 + 128)>':
            '#map12 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128 + 16384)>',
    }
    for old, new in maps.items():
        assert aic.count(old) == 1
        aic = aic.replace(old, new, 1)
    assert aiv.count("strides: [256, 1]") == 2
    assert aiv.count("strided<[256, 1], offset: ?>") == 4
    aiv = aiv.replace("strides: [256, 1]", "strides: [128, 1]")
    aiv = aiv.replace("strided<[256, 1], offset: ?>", "strided<[128, 1], offset: ?>")

    lines = aic.splitlines(keepends=True)
    for label, view, offset, base in (
        ("start", "%reinterpret_cast_27", "%47", 147456),
        ("loop", "%reinterpret_cast_39", "%100", 311296),
    ):
        indices = [i for i, line in enumerate(lines)
                   if line.lstrip().startswith(f"{view} = memref.reinterpret_cast %arg12 to offset: [{offset}]")]
        start, = indices
        view_line, l1, src_cast, dst_cast, call = lines[start:start + 5]
        assert "sizes: [128, 256]" in view_line
        assert "16x8x16x16xbf16" in l1 and "hivm.hir.pointer_cast" in l1
        assert "memref.cast" in src_cast and "memref.cast" in dst_cast
        assert "func.call @nd2nz_bfloat16_t(" in call
        indent = view_line[:len(view_line) - len(view_line.lstrip())]
        # Keep the original full-sized L1 descriptor for the K256 MMA.
        lines[start:start + 5] = [l1] + [indent + line + "\n" for line in loads(label, offset, base)]
    return "".join(lines) + AIV + aiv


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_IR
    args.output.write_bytes(transform(raw.decode("utf-8")).encode("utf-8"))
