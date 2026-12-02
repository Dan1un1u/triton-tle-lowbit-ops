"""Group paged-prefill tasks by their shared KV head on the frozen launch grid."""
from hashlib import sha256
from pathlib import Path
import argparse
import re


INDEX_BLOCK = """    %2 = arith.divsi %1, %arg19 : i32
    %3 = arith.remsi %2, %arg18 : i32
    %4 = arith.muli %arg19, %arg18 : i32
    %5 = arith.divsi %1, %4 : i32
    %6 = arith.remsi %5, %arg17 : i32
"""
HEAD_MAJOR = """    %2 = arith.divsi %1, %arg19 : i32
    %dispatch_groups_per_kv = arith.constant 4 : i32
    %dispatch_tasks_per_kv = arith.muli %arg17, %dispatch_groups_per_kv : i32
    %dispatch_kv = arith.divsi %2, %dispatch_tasks_per_kv : i32
    %dispatch_inside_kv = arith.remsi %2, %dispatch_tasks_per_kv : i32
    %dispatch_head_first = arith.muli %dispatch_kv, %dispatch_groups_per_kv : i32
    %dispatch_head_lane = arith.remsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %3 = arith.addi %dispatch_head_first, %dispatch_head_lane : i32
    %6 = arith.divsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
"""
REVERSED_TILE = """    %dispatch_forward = arith.divsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %dispatch_last = arith.subi %arg17, %c1_i32 : i32
    %dispatch_reverse = arith.subi %dispatch_last, %dispatch_forward : i32
    %dispatch_second = arith.cmpi ne, %dispatch_kv, %c0_i32 : i32
    %6 = arith.select %dispatch_second, %dispatch_reverse, %dispatch_forward : i32
"""


def verify_schedule(reverse_second_head):
    tiles = 128
    groups = 8
    groups_per_kv = 4
    total = tiles * groups
    original = [(task // groups, task % groups) for task in range(total)]
    head_major = []
    for task in range(total):
        kv, local = divmod(task, tiles * groups_per_kv)
        tile, lane = divmod(local, groups_per_kv)
        if reverse_second_head and kv == 1:
            tile = tiles - 1 - tile
        head_major.append((tile, kv * groups_per_kv + lane))
    assert len(set(head_major)) == total and sorted(head_major) == sorted(original)
    workers = 24
    for name, order in (("original", original), ("kv_head_major", head_major)):
        runs = [order[i:i + workers] for i in range(0, total, workers)]
        mixed = sum(len({group // groups_per_kv for _, group in w}) > 1 for w in runs)
        widest = max(max(tile for tile, _ in w) - min(tile for tile, _ in w) for w in runs)
        print(f"{name}: {mixed}/{len(runs)} index batches touch both KV heads; Q span {widest + 1}")


def transform(source, reverse_second_head):
    assert source.count(INDEX_BLOCK) == 2
    unchanged = source.replace(INDEX_BLOCK, "")
    assert not re.search(r"%[245](?![\w.])", unchanged)
    replacement = HEAD_MAJOR
    if reverse_second_head:
        replacement = HEAD_MAJOR[:HEAD_MAJOR.index("    %6 =")] + REVERSED_TILE
    return source.replace(INDEX_BLOCK, replacement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reverse-second-head", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == args.source_sha256, args.source
    verify_schedule(args.reverse_second_head)
    args.output.write_bytes(transform(raw.decode(), args.reverse_second_head).encode())
