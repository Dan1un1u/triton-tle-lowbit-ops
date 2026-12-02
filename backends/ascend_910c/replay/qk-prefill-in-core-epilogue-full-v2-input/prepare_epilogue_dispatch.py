"""Build a frozen-shape entry using Vector epilogue flags and output."""
import ast
from hashlib import sha256
from pathlib import Path
import sys


ENTRY_SHA = "0b5b78eba5f81195b8fb1346816b64596a334c564977e367d02105768c48adb8"
PREPARE_SHA = "16e6a57b82d4075fa1f106f8c191ae24587947f842fcc3812ecfd153443112dd"


def verified(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest, path
    return raw.decode()


def replace(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def prepare_pages(source):
    source = replace(source, "value_bf16, descriptors,\n", "value_bf16, descriptors, value_head_scales,\n")
    previous = "        tl.store(descriptors + pair, word)\n"
    source = replace(source, previous, previous + """        # The first valid page suffices to test whether a causal prefix has any key.
        first_in_pair = tl.where(valid0, 2 * pair, tl.where(valid1, 2 * pair + 1, 256))
        tl.store(descriptors + 130, tl.min(first_in_pair, axis=0))
        head = tl.arange(0, 2)
        scale_bits = tl.load(value_head_scales + head).to(tl.int32, bitcast=True)
        tl.store(descriptors + 128 + head, scale_bits)
""")
    source = replace(source, "def run(key, value, table, output, tile, descriptors):",
                     "def run(key, value, table, output, tile, descriptors, value_head_scales):")
    source = replace(source, "    grid = ((pages + logical) * heads * (128 // tile),)",
                     """    assert descriptors.shape == (136,) and descriptors.dtype == torch.int32
    assert value_head_scales.dtype == torch.float32 and value_head_scales.numel() == 2
    assert value_head_scales.is_contiguous()
    grid = ((pages + logical) * heads * (128 // tile),)""")
    return replace(source, "*output, descriptors, pages, logical, heads,",
                   "*output, descriptors, value_head_scales, pages, logical, heads,")


FALLBACK = """@triton.jit
def _epilogue_subblock_accepted(raw_flags, start):
    all_lower = (tl.load(raw_flags + start) == -1) & (tl.load(raw_flags + start + 1) == -1)
    all_upper = (tl.load(raw_flags + start + 8) == -1) & (tl.load(raw_flags + start + 9) == -1)
    return all_lower & all_upper


@triton.jit
def prepare_epilogue_fallback_tiles(
    raw_flags, prefix_flags, query_codes, query_scales, offsets, fallback_query, fallback_scales,
    TILES: tl.constexpr, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr,
):
    tile, group = tl.program_id(0), tl.program_id(1)
    task = group * TILES + tile
    left = _epilogue_subblock_accepted(raw_flags, 32 * task)
    right = _epilogue_subblock_accepted(raw_flags, 32 * task + 16)
    halves = tl.arange(0, 2)
    flags = tl.where(halves == 0, left, right).to(tl.int32)
    tl.store(prefix_flags + 2 * task + halves, flags)
    if ~left | ~right:
        first, count, q0 = _query_tile(offsets, tile, group // (HEADS // 2), MAX_QUERY, TOKENS)
        if q0 < count:
            cols = tl.arange(0, 128)
            for half in range(2):
                rows = half * 64 + tl.arange(0, 64)
                source = _query_address(rows, first, q0, group, HEADS)
                live = q0 + rows // 2 < count
                codes = tl.load(query_codes + source[:, None] * 128 + cols[None, :],
                                live[:, None], other=0)
                dst = (task * 128 + rows[:, None]) * 128 + cols[None, :]
                tl.store(fallback_query + dst, codes)
                scales = tl.load(query_scales + source, live, other=0.0)
                tl.store(fallback_scales + task * 128 + rows, scales)
"""

def prepare_entry(source):
    source = replace(source, "from prepare_kv_with_plan import run as prepare_kv_with_plan",
                     "from prepare_epilogue_pages import run as prepare_kv_with_plan")
    end = source.index("def npu_paired_paged_prefill(")
    source = source[:end] + FALLBACK + "\n\n" + source[end:]
    source = replace(source, "    assert carry_pv and queries == 8192 and keys == 32768\n",
                     """    assert carry_pv and queries == 8192 and keys == 32768
    assert grouped_fallback and fused_kv and normalize_tokens == 32 and packed_page_indices
    assert workspace_tiles == 128 and output.is_contiguous() and output.dtype in (torch.float16, torch.bfloat16)
    assert lengths.shape == (1,) and offsets.shape == (2,)
""")
    source = replace(source, "prefix_table = torch.empty((128,), dtype=torch.int32, device=device)",
                     "prefix_table = torch.empty((136,), dtype=torch.int32, device=device)")
    source = replace(source, "prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table)",
                     "prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table, value_head_scales)")
    flags = "prefix_flags = torch.empty((tasks, 2), dtype=torch.int32, device=device)"
    source = replace(source, flags, flags + "\n        raw_flags = torch.empty((tasks, 2, 16), dtype=torch.int32, device=device)")
    source = replace(source, "scores, carry_probabilities, anchor, denominator, numerator, first_tile,",
                     """scores, carry_probabilities, output.view(torch.float32),
                raw_flags.view(torch.float32), numerator, first_tile,""")
    start = source.index("            guard_args = (")
    end = source.index("        if grouped_fallback:", start)
    source = source[:start] + source[end:]
    before_mark = "        if grouped_fallback:\n            mark_fallback_groups"
    source = replace(source, before_mark, """            prepare_epilogue_fallback_tiles[grid](
                raw_flags, prefix_flags, q.codes, q.scales, offsets, query, qs, tiles, queries, tokens, heads,
                num_warps=4, multibuffer=False,
            )
        if grouped_fallback:
            mark_fallback_groups""")
    return source


if __name__ == "__main__":
    entry, prepare, result = map(Path, sys.argv[1:])
    for name, source in (
        ("prepare_epilogue_pages.py", prepare_pages(verified(prepare, PREPARE_SHA))),
        ("attention_epilogue.py", prepare_entry(verified(entry, ENTRY_SHA))),
    ):
        ast.parse(source)
        (result / name).write_bytes(source.encode())
