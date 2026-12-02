"""Build an epilogue entry that packs just the query tiles named by the bitmap."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from compact_fallback import EXPECTED, prepare as compact
from prepare_epilogue_dispatch import replace


def prepare(source):
    source = compact(source)
    source = replace(source, "import torch\n", "import torch\nfrom pack_rejected import pack_rejected_bits\n")
    source = replace(source, "def prepare_epilogue_fallback_tiles(raw_flags, prefix_flags, needs_pack, enabled,",
                     "def prepare_epilogue_fallback_tiles(raw_flags, prefix_flags, enabled,")
    source = replace(source, """    tl.store(needs_pack + worker * SPAN + tl.arange(0, SPAN), rejected)
    tl.store(enabled + worker, tl.max(rejected, axis=0))
""", """    shifts = tl.arange(0, SPAN)
    bits = tl.sum(rejected.to(tl.uint32) << shifts, axis=0)
    tl.store(enabled + worker, bits.to(tl.int32, bitcast=True))
""")
    start = source.index("@triton.jit\ndef pack_rejected_q(")
    end = source.index("def npu_paired_paged_prefill(", start)
    source = source[:start] + source[end:]
    source = replace(source, "        needs_pack = torch.empty((tasks,), dtype=torch.int32, device=device)\n", "")
    source = replace(source, "raw_flags, prefix_flags, needs_pack, enabled, span,", "raw_flags, prefix_flags, enabled, span,")
    return replace(source, """            pack_rejected_q[grid](needs_pack, q.codes, q.scales, offsets, query, qs, tiles, queries,
                                  tokens, heads, num_warps=4, multibuffer=False)
""", """            pack_rejected_bits[(workers, 2, 1)](
                enabled, q.codes, q.scales, offsets, query, qs, span, tiles, queries, tokens, heads,
                num_warps=4, multibuffer=False,
            )
""")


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
