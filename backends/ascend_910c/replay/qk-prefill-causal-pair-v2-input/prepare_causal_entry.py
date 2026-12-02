"""Specialize the existing joined tail to execute only rejected tiles."""
import argparse
from hashlib import sha256
from pathlib import Path
from textwrap import indent


JOINED_SHA = "7f522f445eea7fc07933bbf50763bf45db7a9791f5ad6839748887f16e4c90b7"


def unique(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def skip_rejected_scope(source, mode, end):
    scope = f'    with cv.scope(core_mode="{mode}"):\n'
    left, right = source.split(scope, 1)
    body, closing = right.split(end, 1)
    return left + scope + "        if compute_tail:\n" + indent(body.rstrip() + "\n", "    ") + end + closing


def transform(source):
    # The fused prefix already wrote numerator, denominator and anchor at task.
    # Accepted tiles leave those buffers untouched. Others recompute from zero.
    source = unique(source, "    read_prefix = True\n", "    read_prefix = True\n    compute_tail = True\n")
    source = unique(source, """            first_pair = tl.where(use_carried, full, 0)
            pairs = total_pairs - first_pair
            read_prefix = use_carried
""", """            first_pair = 0
            pairs = total_pairs
            read_prefix = False
            compute_tail = ~use_carried
""")
    source = skip_rejected_scope(source, "cube", '\n    with cv.scope(core_mode="vector"):\n')
    source = skip_rejected_scope(source, "vector", "\n\ndef npu_paired_paged_prefill")
    source = unique(source, "    heads = q.codes.shape[1]\n", """    assert carry_pv and queries == 8192 and keys == 32768
    assert q.codes.shape == (8192, 16, 128) and table.shape == (1, 256)
    heads = q.codes.shape[1]
""")
    source = unique(source, "    state_tasks = 2 * tasks if carry_pv else tasks\n", "    state_tasks = tasks\n")
    source = unique(source, """        # The tail selects its source by task offset and writes the final state in the first half.
        numerator[:tasks].zero_()
        prefix_num, prefix_den, prefix_anchor = numerator[tasks:], denominator[tasks:], anchor[tasks:]
""", "")
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == JOINED_SHA
    args.output.write_bytes(transform(raw.decode()).encode())
