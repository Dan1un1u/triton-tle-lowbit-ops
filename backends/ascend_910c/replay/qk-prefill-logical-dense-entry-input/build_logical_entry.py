"""Use logical page preparation when the backing pool exceeds the fixed grid."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path

from prepare_epilogue_dispatch import replace
from sparse_fallback import EXPECTED, prepare as prepare_sparse


def prepare(source):
    entry = prepare_sparse(source)
    entry = replace(entry, "from prepare_epilogue_pages import run as prepare_kv_with_plan\n",
                    """from prepare_epilogue_pages import run as prepare_kv_with_plan
from prepare_logical_pages import buffers as logical_buffers, run as prepare_logical_pages
""")
    return replace(entry, """    if fused_kv:
        prepared = kv_buffers(k, table)
        if packed_page_indices:
            assert pages == 256 and batch == 1
            prefix_table = torch.empty((136,), dtype=torch.int32, device=device)
            prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table, value_head_scales)
        else:
            prepare_kv(k, v, table, prepared, 128)
""", """    if fused_kv:
        if packed_page_indices:
            assert batch == 1
            prefix_table = torch.empty((136,), dtype=torch.int32, device=device)
            if pages == logical_pages:
                prepared = kv_buffers(k, table)
                prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table, value_head_scales)
            else:
                prepared = logical_buffers(k, table)
                mapped_table = torch.empty_like(table)
                prepare_logical_pages(k, v, table, prepared, 128, prefix_table, value_head_scales, mapped_table)
                table = mapped_table
                pages = logical_pages
        else:
            prepared = kv_buffers(k, table)
            prepare_kv(k, v, table, prepared, 128)
""")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    raw = args.baseline.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED
    code = prepare(raw.decode())
    ast.parse(code)
    args.destination.write_bytes(code.encode())


if __name__ == "__main__":
    main()
