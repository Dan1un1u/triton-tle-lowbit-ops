"""Decode the epilogue's packed flags in groups, then pack only rejected Q tiles."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from prepare_epilogue_dispatch import replace


EXPECTED = "495a4f6a681282437cbe875bc695ace358f2393bcf1662b8b91f33e1bd3dafe7"

DECODE = """@triton.jit
def prepare_epilogue_fallback_tiles(raw_flags, prefix_flags, needs_pack, enabled, SPAN: tl.constexpr):
    worker = tl.program_id(0)
    task_halves = worker * (SPAN * 2) + tl.arange(0, SPAN * 2)
    words = tl.arange(0, 16)
    raw = tl.load(raw_flags + task_halves[:, None] * 16 + words[None, :])
    used = (words == 0) | (words == 1) | (words == 8) | (words == 9)
    ok = tl.min(((raw == -1) | ~used[None, :]).to(tl.int32), axis=1)
    tl.store(prefix_flags + task_halves, ok)
    rejected = 1 - tl.min(ok.reshape((SPAN, 2)), axis=1)
    tl.store(needs_pack + worker * SPAN + tl.arange(0, SPAN), rejected)
    tl.store(enabled + worker, tl.max(rejected, axis=0))


"""


def prepare(source):
    start = source.index("@triton.jit\ndef _epilogue_subblock_accepted(")
    end = source.index("@triton.jit\ndef prepare_epilogue_fallback_tiles(", start)
    source = source[:start] + DECODE + source[end:]
    source = replace(source, """def prepare_epilogue_fallback_tiles(
    raw_flags, prefix_flags, query_codes, query_scales, offsets, fallback_query, fallback_scales,
""", """def pack_rejected_q(
    needs_pack, query_codes, query_scales, offsets, fallback_query, fallback_scales,
""")
    start = source.index("    left = _epilogue_subblock_accepted(")
    end = source.index("        first, count, q0", start)
    source = source[:start] + "    if tl.load(needs_pack + task) != 0:\n" + source[end:]
    source = replace(source, """        workers = 24
        span = triton.cdiv(tasks, workers)
        enabled = torch.empty((workers,), dtype=torch.int32, device=device)
""", """        span = 32
        assert tasks % span == 0
        workers = tasks // span
        enabled = torch.empty((workers,), dtype=torch.int32, device=device)
        needs_pack = torch.empty((tasks,), dtype=torch.int32, device=device)
""")
    source = replace(source, """            prepare_epilogue_fallback_tiles[grid](
                raw_flags, prefix_flags, q.codes, q.scales, offsets, query, qs, tiles, queries, tokens, heads,
                num_warps=4, multibuffer=False,
            )
        if grouped_fallback:
            mark_fallback_groups[(workers,)](prefix_flags, enabled, tasks, span, triton.next_power_of_2(span),
                                            num_warps=4, multibuffer=False)
""", """        if grouped_fallback:
            prepare_epilogue_fallback_tiles[(workers,)](
                raw_flags, prefix_flags, needs_pack, enabled, span, num_warps=4, multibuffer=False,
            )
            pack_rejected_q[grid](needs_pack, q.codes, q.scales, offsets, query, qs, tiles, queries,
                                  tokens, heads, num_warps=4, multibuffer=False)
""")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    payload = args.baseline.read_bytes()
    assert sha256(payload).hexdigest() == EXPECTED
    source = prepare(payload.decode())
    ast.parse(source)
    args.destination.write_bytes(source.encode())


if __name__ == "__main__":
    main()
