"""Balance the causal page-pair counts while keeping the KV-head batches."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

from lower_kv_head_dispatch import HEAD_MAJOR, INDEX_BLOCK, REVERSED_TILE, transform


TILES = 128
GROUPS_PER_HEAD = 4
PHYSICAL_CUBE = 24
SWAPS = ((4, 126), (5, 127), (128, 250), (129, 251), (10, 20), (11, 21), (2, 6), (3, 7), (22, 24))
SOURCE_SHA = "e5796d23049ee725a2a3f34884e8ae478b1cac486d95027a066f38339c67f2f7"
ORDERS = ("reverse_second", "balanced", "longest_first")


def baseline_tile(slot):
    head, tile = divmod(slot, TILES)
    return tile if head == 0 else TILES - 1 - tile


def simulate(order, swaps):
    work = [[] for _ in range(PHYSICAL_CUBE)]
    tasks = []
    for slot in range(2 * TILES):
        head, local = divmod(slot, TILES)
        if order == "longest_first":
            tile = TILES - 1 - local
        else:
            tile = baseline_tile(swaps.get(slot, slot) if order == "balanced" else slot)
        for lane in range(GROUPS_PER_HEAD):
            core = (slot * GROUPS_PER_HEAD + lane) % PHYSICAL_CUBE
            pair_count = 97 + tile // 4
            work[core].append(pair_count)
            tasks.append((tile, head * GROUPS_PER_HEAD + lane))
    assert sorted(tasks) == list(itertools.product(range(TILES), range(2 * GROUPS_PER_HEAD)))
    totals = [sum(wave) for wave in work]
    n, n_cross_head = 0, 0
    for begin in range(0, len(tasks), PHYSICAL_CUBE):
        wave = tasks[begin:begin + PHYSICAL_CUBE]
        n += 1
        n_cross_head += len({group // GROUPS_PER_HEAD for _, group in wave}) > 1
    return {"tiles": len(tasks), "hypothetical_cyclic_cube_pairs": totals,
            "max_pairs": max(totals), "min_pairs": min(totals),
            "logical_chunks": n, "cross_kv_head_chunks": n_cross_head}


def lower(source, order, swaps):
    result = transform(source, reverse_second_head=True)
    if order == "reverse_second":
        return result
    last = "    %6 = arith.select %dispatch_second, %dispatch_reverse, %dispatch_forward : i32\n"
    assert HEAD_MAJOR.count(INDEX_BLOCK) == 0 and REVERSED_TILE.endswith(last)
    assert result.count(last) == 2
    if order == "longest_first":
        replacement = "    %6 = arith.subi %dispatch_last, %dispatch_forward : i32\n"
        return result.replace(last, replacement)
    switch = [
        last.replace("%6", "%dispatch_unswapped"),
        "    %dispatch_slot = arith.divsi %2, %dispatch_groups_per_kv : i32\n",
    ]
    previous = "%dispatch_unswapped"
    for offset, (original, alternative) in enumerate(sorted(swaps.items())):
        value = baseline_tile(alternative)
        switch.extend((
            f"    %dispatch_slot_{offset} = arith.constant {original} : i32\n",
            f"    %dispatch_target_{offset} = arith.constant {value} : i32\n",
            f"    %dispatch_hit_{offset} = arith.cmpi eq, %dispatch_slot, %dispatch_slot_{offset} : i32\n",
            f"    %dispatch_selected_{offset} = arith.select %dispatch_hit_{offset}, "
            f"%dispatch_target_{offset}, {previous} : i32\n",
        ))
        previous = f"%dispatch_selected_{offset}"
    switch[-1] = switch[-1].replace(previous, "%6")
    return result.replace(last, "".join(switch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE_SHA
    swaps = {}
    for left, right in SWAPS:
        assert left // TILES == right // TILES
        assert left not in swaps and right not in swaps
        swaps[left], swaps[right] = right, left
    stats = {order: simulate(order, swaps) for order in ORDERS}
    assert stats["balanced"]["max_pairs"] < stats["reverse_second"]["max_pairs"]
    (args.output / "schedule-model.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    for order in ("balanced", "longest_first"):
        (args.output / (order + ".mlir")).write_bytes(lower(raw.decode(), order, swaps).encode())


if __name__ == "__main__":
    main()
