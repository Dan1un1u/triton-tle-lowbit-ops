"""Materialize page-pair descriptors inside the existing page preparation."""
import ast
from hashlib import sha256
from pathlib import Path
import sys


ENTRY_SHA = "da4f82cfc2e710906c2c5444d878214bcf527691459930e2c7fc564d40082fbd"
PREPARE_SHA = "3ee26b8d9c99896818a7c6c816d36732f260544ff1c24a2017407a2090efc560"


def pinned(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected
    return raw.decode()


def replace(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def add_plan(source):
    source = replace(source, "words_out, value_fp16, value_bf16,\n",
                     "words_out, value_fp16, value_bf16, descriptors,\n")
    marker = "    tile = tl.program_id(0)\n"
    source = replace(source, marker, marker + """    if tile == 0:
        pair = tl.arange(0, 128)
        p0 = tl.load(table + 2 * pair)
        p1 = tl.load(table + 2 * pair + 1)
        valid0 = (p0 >= 0) & (p0 < PHYSICAL)
        valid1 = (p1 >= 0) & (p1 < PHYSICAL)
        p0 = tl.where(valid0, p0, 0)
        p1 = tl.where(valid1, p1, 0)
        word = p0 | (p1 << 8) | (valid0.to(tl.int32) << 16) | (valid1.to(tl.int32) << 17)
        tl.store(descriptors + pair, word)
""")
    source = replace(source, "def run(key, value, table, output, tile):",
                     "def run(key, value, table, output, tile, descriptors):")
    source = replace(source, "*output, pages, logical, heads,",
                     "*output, descriptors, pages, logical, heads,")
    return source


def add_dispatch(source):
    source = replace(source, "from prepare_kv import buffers as kv_buffers, run as prepare_kv\n",
                     "from prepare_kv import buffers as kv_buffers, run as prepare_kv\n"
                     "from prepare_kv_with_plan import run as prepare_kv_with_plan\n")
    source = replace(source, "fused_kv=False, normalize_tokens=0):",
                     "fused_kv=False, normalize_tokens=0, packed_page_indices=False):")
    source = replace(source, "    if fused_kv:\n        prepared = kv_buffers(k, table)\n"
                     "        prepare_kv(k, v, table, prepared, 128)\n",
                     """    prefix_table = table
    if fused_kv:
        prepared = kv_buffers(k, table)
        if packed_page_indices:
            assert pages == 256 and batch == 1
            prefix_table = torch.empty((128,), dtype=torch.int32, device=device)
            prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table)
        else:
            prepare_kv(k, v, table, prepared, 128)
""")
    return replace(source, "q.codes, key, carry_value, q.scales, carried_scale, table, lengths, offsets,",
                   "q.codes, key, carry_value, q.scales, carried_scale, prefix_table, lengths, offsets,")


if __name__ == "__main__":
    original, prepare, result = map(Path, sys.argv[1:])
    for name, source in (
        ("prepare_kv_with_plan.py", add_plan(pinned(prepare, PREPARE_SHA))),
        ("attention_packed_pages.py", add_dispatch(pinned(original, ENTRY_SHA))),
    ):
        ast.parse(source)
        (result / name).write_bytes(source.encode())
