"""Bind the raw Q codes and defer the packed copy to the fallback guard."""
import argparse
from hashlib import sha256
from pathlib import Path


ENTRY_SHA = "d0c28e67e4c3f9f8b6f3bd2ee7d7aa79d0706cd231d31c867d17df8e7ceaaebc"
GUARD_SHA = "d147f2705f86da9448137b96fa058b083068dc3b881a99eee4f4d2caf2fb7cfb"


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def entry(source):
    old_import = "from .attention_ascend import _query_tile, finish_contiguous, pack_query"
    source = replace_once(source, old_import, """from .attention_ascend import _query_tile, finish_contiguous
from query_direct_support import pack_query_scales""")
    old_pack = """    pack_query[(tiles, groups, 2)](
        q.codes, q.scales, offsets, query, qs,
        tiles, queries, tokens, heads, num_warps=4, multibuffer=False,
    )"""
    source = replace_once(source, old_pack, """    assert q.codes.is_contiguous() and q.scales.is_contiguous()
    pack_query_scales[(tiles, groups)](
        q.scales, offsets, qs, tiles, queries, tokens, heads, num_warps=4, multibuffer=False,
    )""")
    source = replace_once(source, "                query, key, carry_value, qs,", "                q.codes, key, carry_value, qs,")
    return replace_once(
        source, "                denominator, prefix_flags, value_head_scales, table, lengths, offsets, first_tile,",
        "                denominator, prefix_flags, value_head_scales, table, lengths, offsets, first_tile, q.codes, query,",
    )


def guard(source):
    source = replace_once(source, "import _query_tile", "import _query_address, _query_tile")
    source = replace_once(source, "offsets, first_tile,", "offsets, first_tile, query_codes, fallback_query,")
    source = replace_once(source, "    _, count, q0 =", "    first, count, q0 =")
    old_store = "    tl.store(prefix_flags + 2 * task + tl.arange(0, 2), (usable_scale & accepted).to(tl.int32))"
    new_store = """    flags = (usable_scale & accepted).to(tl.int32)
    tl.store(prefix_flags + 2 * task + tl.arange(0, 2), flags)
    if (tl.min(flags, axis=0) == 0) & (q0 < count):
        cols = tl.arange(0, 128)
        for half in range(2):
            rows = half * 64 + tl.arange(0, 64)
            source = _query_address(rows, first, q0, group, HEADS)
            codes = tl.load(query_codes + source[:, None] * 128 + cols[None, :],
                            (q0 + rows // 2 < count)[:, None], other=0)
            destination = (task * 128 + rows[:, None]) * 128 + cols[None, :]
            tl.store(fallback_query + destination, codes)"""
    return replace_once(source, old_store, new_store)


def verified(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path
    return raw.decode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("entry", type=Path)
    cli.add_argument("guard", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    (args.output / "attention_query_direct.py").write_bytes(entry(verified(args.entry, ENTRY_SHA)).encode())
    (args.output / "guard_query_direct.py").write_bytes(guard(verified(args.guard, GUARD_SHA)).encode())
