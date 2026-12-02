"""Feed raw scales to the prefix and prepare packed scales only for fallback."""
import argparse
from pathlib import Path

from prepare_direct_entry import replace_once, verified


ENTRY_SHA = "5e26690308513d806b2cc8fd448fdd2c75cd5e948a7a5fa1d5694bbbc6ce1dec"
GUARD_SHA = "229c9b8e50dbb8c09db45a476d4496c08f0c8c890b5078a6a1844db0bc5db1e2"


def entry(source):
    source = replace_once(source, "from query_direct_support import pack_query_scales\n", "")
    old_pack = """    pack_query_scales[(tiles, groups)](
        q.scales, offsets, qs, tiles, queries, tokens, heads, num_warps=4, multibuffer=False,
    )
"""
    source = replace_once(source, old_pack, "")
    source = replace_once(source, "                q.codes, key, carry_value, qs,", "                q.codes, key, carry_value, q.scales,")
    return replace_once(
        source, "                denominator, prefix_flags, value_head_scales, table, lengths, offsets, first_tile, q.codes, query,",
        "                denominator, prefix_flags, value_head_scales, table, lengths, offsets, first_tile, q.codes, query, q.scales, qs,",
    )


def guard(source):
    source = replace_once(
        source, "offsets, first_tile, query_codes, fallback_query,",
        "offsets, first_tile, query_codes, fallback_query, query_scales, fallback_scales,",
    )
    return replace_once(source, "            tl.store(fallback_query + destination, codes)",
                        """            tl.store(fallback_query + destination, codes)
            scales = tl.load(query_scales + source, q0 + rows // 2 < count, other=0.0)
            tl.store(fallback_scales + task * 128 + rows, scales)""")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    output = args.output
    source_entry = verified(output / "attention_query_direct.py", ENTRY_SHA)
    source_guard = verified(output / "guard_query_direct.py", GUARD_SHA)
    (output / "attention_qscale_direct.py").write_bytes(entry(source_entry).encode())
    (output / "guard_qscale_direct.py").write_bytes(guard(source_guard).encode())
