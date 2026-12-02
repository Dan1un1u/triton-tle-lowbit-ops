"""Schedule the existing online fallback using one worker per Cube."""
import ast
from hashlib import sha256
from pathlib import Path
import sys
from textwrap import indent


PREFIX = "21c49c58b7f55b1930f3e53d066693d69e996dbbcb002c41782a6843302fea8a"
SCAN = """
@triton.jit
def mark_fallback_groups(flags, enabled, TASKS: tl.constexpr, SPAN: tl.constexpr, LANES: tl.constexpr):
    lane = tl.arange(0, LANES)
    worker = tl.program_id(0)
    task = worker * SPAN + lane
    valid = (lane < SPAN) & (task < TASKS)
    left = tl.load(flags + 2 * task, valid, other=1)
    right = tl.load(flags + 2 * task + 1, valid, other=1)
    rejected = (left == 0) | (right == 0)
    tl.store(enabled + worker, tl.max(rejected.to(tl.int32), axis=0))
"""


def replace_once(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def grouped_fallback(function):
    split = "    local_tile, group = tl.program_id(0), tl.program_id(1)\n"
    signature, body = function.split(split, 1)
    signature = replace_once(signature, "def token_prefill_pairs(\n", "def token_prefill_grouped(\n    enabled,\n")
    signature = replace_once(signature, "    JOINED: tl.constexpr = False,\n",
                             "    JOINED: tl.constexpr, SPAN: tl.constexpr,\n")
    loop = """    worker = tl.program_id(0)
    start = worker * SPAN
    stop = tl.minimum(start + SPAN, STATE_TASKS)
    if tl.load(enabled + worker) != 0:
        for logical in range(start, stop):
            local_tile = logical % TILES
            group = logical // TILES
            left = tl.load(prefix_flags + 2 * logical)
            right = tl.load(prefix_flags + 2 * logical + 1)
            if (left == 0) | (right == 0):
"""
    return signature + loop + indent(body, " " * 12)


def prepare(source):
    source = replace_once(source, "value_head_scales, workspace_tiles, carry_pv=False):",
                          "value_head_scales, workspace_tiles, carry_pv=False, grouped_fallback=False):")
    source = replace_once(source, "    assert q.codes.is_contiguous() and q.scales.is_contiguous()\n", """    if grouped_fallback:
        assert workspace_tiles == tiles and batch == 1
        workers = 24
        span = triton.cdiv(tasks, workers)
        enabled = torch.empty((workers,), dtype=torch.int32, device=device)
    assert q.codes.is_contiguous() and q.scales.is_contiguous()
""")
    first = source.index("        for prefix in ((False,) if carry_pv else (True, False)):")
    last = source.index("    finish_contiguous[", first)
    dense = source[first:last]
    assert "token_prefill_pairs[grid]" in dense
    grouped = """        if grouped_fallback:
            mark_fallback_groups[(workers,)](prefix_flags, enabled, tasks, span, triton.next_power_of_2(span),
                                            num_warps=4, multibuffer=False)
            token_prefill_grouped[(workers,)](
                enabled, query, key, value, qs, ks, table, lengths, offsets,
                scores, probabilities, products, anchor, denominator, numerator, prefix_flags, first_tile,
                tiles, workspace_tiles, queries, keys, tokens, heads, kv_heads, pages, table.stride(0),
                logical_pages, max_pairs, 128 ** -0.5, 32, False, tasks, JOINED=True, SPAN=span,
                num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
            )
        else:
"""
    source = source[:first] + grouped + indent(dense, " " * 4) + source[last:]
    tree = ast.parse(source)
    original, = (item for item in tree.body
                 if isinstance(item, ast.FunctionDef) and item.name == "token_prefill_pairs")
    lines = source.splitlines(keepends=True)
    first_line = original.decorator_list[0].lineno - 1
    body = "".join(lines[first_line:original.end_lineno])
    assert lines[first_line].startswith("@triton.jit")
    lines.insert(original.end_lineno, "\n\n" + SCAN + "\n\n" + grouped_fallback(body))
    result = "".join(lines)
    ast.parse(result)
    return result


if __name__ == "__main__":
    path, out = map(Path, sys.argv[1:])
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == PREFIX, path
    out.write_bytes(prepare(raw.decode()).encode())
