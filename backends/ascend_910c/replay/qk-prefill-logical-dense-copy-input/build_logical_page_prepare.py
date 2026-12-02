"""Produce a page preparation kernel whose output addresses use logical page IDs."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path


SOURCE_SHA = "070924078dfaab93c0201b1067edbabfa933e4243f553172517ca289116aee8b"


def replace(source, before, after):
    assert source.count(before) == 1, (source.count(before), before)
    return source.replace(before, after)


def remap(source):
    source = replace(source, "value_bf16, descriptors, value_head_scales,\n",
                     "value_bf16, descriptors, value_head_scales, mapped_table,\n")
    source = replace(source, """        p0 = tl.where(valid0, p0, 0)
        p1 = tl.where(valid1, p1, 0)
""", """        logical0 = 2 * pair
        logical1 = logical0 + 1
        tl.store(mapped_table + logical0, tl.where(valid0, logical0, -1))
        tl.store(mapped_table + logical1, tl.where(valid1, logical1, -1))
        p0 = tl.where(valid0, logical0, 0)
        p1 = tl.where(valid1, logical1, 0)
""")
    source = replace(source, "key_tiles: tl.constexpr = PHYSICAL * HEADS * tiles_per_page",
                     "key_tiles: tl.constexpr = LOGICAL * HEADS * tiles_per_page")
    source = replace(source, """        physical_page = tile // (HEADS * tiles_per_page)
        head = (tile // tiles_per_page) % HEADS
        indices = physical_page * K_PAGE + rows * K_ROW + head * K_HEAD
        tile_key = tl.load(key + indices[:, None] + col[None, :])
        output_rows = (physical_page * HEADS + head) * 128 + rows
        tl.store(key_out + output_rows[:, None] * 128 + col[None, :], tile_key)
        scale = tl.load(key_scale + physical_page * KS_PAGE + rows * KS_ROW + head * KS_HEAD)
""", """        logical_page = tile // (HEADS * tiles_per_page)
        head = (tile // tiles_per_page) % HEADS
        physical_page = tl.load(table + logical_page).to(tl.int64)
        valid = (physical_page >= 0) & (physical_page < PHYSICAL)
        safe = tl.where(valid, physical_page, 0)
        indices = safe * K_PAGE + rows * K_ROW + head * K_HEAD
        tile_key = tl.load(key + indices[:, None] + col[None, :], valid, other=0)
        output_rows = (logical_page * HEADS + head) * 128 + rows
        tl.store(key_out + output_rows[:, None] * 128 + col[None, :], tile_key)
        scale = tl.load(key_scale + safe * KS_PAGE + rows * KS_ROW + head * KS_HEAD, valid, other=1.0)
""")
    source = replace(source, """        physical_page = tl.load(table + logical_page)
        physical_page = tl.where((physical_page >= 0) & (physical_page < PHYSICAL), physical_page, 0)
        indices = physical_page * V_PAGE + rows * V_ROW + head * V_HEAD
        tile_value = tl.load(value + indices[:, None] + col[None, :])
""", """        physical_page = tl.load(table + logical_page).to(tl.int64)
        valid = (physical_page >= 0) & (physical_page < PHYSICAL)
        safe = tl.where(valid, physical_page, 0)
        indices = safe * V_PAGE + rows * V_ROW + head * V_HEAD
        tile_value = tl.load(value + indices[:, None] + col[None, :], valid, other=0)
""")
    source = replace(source, "    pages, page_size, heads, width = key.codes.shape\n",
                     "    _, page_size, heads, width = key.codes.shape\n")
    source = replace(source, "    n = table.shape[1]\n", "    pages = n = table.shape[1]\n")
    source = replace(source, "def run(key, value, table, output, tile, descriptors, value_head_scales):",
                     "def run(key, value, table, output, tile, descriptors, value_head_scales, mapped_table):")
    source = replace(source, "    grid = ((pages + logical) * heads * (128 // tile),)",
                     """    assert pages > 0 and mapped_table.shape == table.shape and mapped_table.dtype == torch.int32
    assert mapped_table.is_contiguous() and table.dtype == torch.int32
    grid = ((2 * logical) * heads * (128 // tile),)""")
    return replace(source, "*output, descriptors, value_head_scales, pages, logical, heads,",
                   "*output, descriptors, value_head_scales, mapped_table, pages, logical, heads,")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE_SHA
    source = remap(raw.decode())
    ast.parse(source)
    args.destination.write_bytes(source.encode())


if __name__ == "__main__":
    main()
