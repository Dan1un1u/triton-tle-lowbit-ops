"""Exact task permutations for 24 Cube sites with two Vector sub-blocks each.

The same logical task is used on both sides of each pipeline. Nothing in
the probability page, its storage, the output address, or the KV order
changes. We only choose which complete query/head tile a site works on.
"""

from hashlib import sha256
from pathlib import Path

import vector_lanes

# For a group of eight sites, the first two groups have 43 iterations,
# the last has 42. Exchange whole octets of tasks. In each of the three
# contexts, transfer respectively 7, 12 or 17 visible pages per long
# site (one setup/drain is worth roughly three pages).
SHORT = (2, 5, 8, 11)
LONG = {
    16384: (12, 21, 22, 25),
    24576: (24, 30, 28, 37),
    32768: (33, 42, 40, 46),
}
CASES = {
    "balance": (False, "balance"),
    "balance3": (True, "balance"),
    "spread3": (True, "spread"),
    "heads3": (True, "heads"),
    "balance_heads3": (True, "balance", "heads"),
    "balance_spread3": (True, "balance", "spread"),
}


def register():
    cases = vector_lanes.register()
    for name, (anchor, *_) in CASES.items():
        switches = cases["fast3"] if anchor else ()
        assert cases.setdefault(name, switches) == switches
    return cases


def permutation(task, context, actions):
    site = task % 24
    if "spread" in actions:
        count = 43 if site < 16 else 42
        task = site + 24 * ((task // 24 + (site % 4) * 11) % count)
    if "balance" in actions:
        group, lane = divmod(task, 8)
        for a, b in zip(SHORT, LONG[context]):
            if group in (a, b):
                group = a + b - group
                break
        task = group * 8 + lane
    if "heads" in actions and (task & 2):
        # Change KV head while retaining the original causal position.
        task ^= 1020
    return task


def loads(ctx, actions):
    order = [permutation(t, ctx, actions) for t in range(1024)]
    assert sorted(order) == list(range(1024))

    def pages(t):
        tile = t % 512 // 4
        if t >= 512:
            tile = 127 - tile
        return (ctx - 8192) // 512 + tile // 8 + 1

    return [sum(pages(t) for t in order[k::24]) for k in range(24)]


def definitions(cfg):
    ctx = cfg["standalone_context"]
    choices = {name: list(CASES[name]) for name in cfg["vector_study"] if name in CASES}
    if not choices:
        return None
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "cases": choices,
        "work_pages": {
            "original": loads(ctx, ()),
            **{name: loads(ctx, v[1:]) for name, v in choices.items()},
        },
    }


def verify(cfg):
    register()
    vector_lanes.verify(cfg)
    assert cfg.get("tile_order") == definitions(cfg)


def schedule(actions):
    """Return MLIR text using only scalar i32 operations in the tile loop."""
    before, body = [], []
    values = {}

    def const(n):
        if n not in values:
            values[n] = f"%ct{n}"
            before.append(f"%ct{n} = arith.constant {n} : i32")
        return values[n]

    def op(lines, key, what):
        lines.append(f"%perm_{key} = arith.{what} : i32")
        return f"%perm_{key}"

    raw = "%launch_id"
    if "spread" in actions:
        more = op(before, "long", f"cmpi slt, %site, {const(16)}")
        limit = op(before, "count", f"select {more}, {const(43)}, {const(42)}")
        lane = op(before, "lane", f"remsi %site, {const(4)}")
        offset = op(before, "shift", f"muli {lane}, {const(24 * 11)}")
        span = op(before, "span", f"muli {limit}, %sites")
        shifted = op(body, "offset", f"addi {raw}, {offset}")
        wrapped = op(body, "wrapped", f"subi {shifted}, {span}")
        wraps = op(body, "wrap", f"cmpi sge, {shifted}, {span}")
        raw = op(body, "spread", f"select {wraps}, {wrapped}, {shifted}")
    if "balance" in actions:
        small = op(before, "small", f"cmpi eq, %context, {const(16384)}")
        mid = op(before, "mid", f"cmpi eq, %context, {const(24576)}")
        g = op(body, "octet", f"divsi {raw}, {const(8)}")
        x = g
        for j, n in enumerate(SHORT):
            a = const(n)
            m = op(
                before,
                f"mh{j}",
                f"select {mid}, {const(LONG[24576][j])}, {const(LONG[32768][j])}",
            )
            b = op(before, f"h{j}", f"select {small}, {const(LONG[16384][j])}, {m}")
            lo = op(body, f"lo{j}", f"cmpi eq, {g}, {a}")
            hi = op(body, f"hi{j}", f"cmpi eq, {g}, {b}")
            y = op(body, f"a{j}", f"select {lo}, {b}, {x}")
            x = op(body, f"b{j}", f"select {hi}, {a}, {y}")
        start = op(body, "base", f"muli {x}, {const(8)}")
        lane = op(body, "low", f"remsi {raw}, {const(8)}")
        raw = op(body, "balanced", f"addi {start}, {lane}")
    if "heads" in actions:
        bit = op(body, "bit", f"andi {raw}, {const(2)}")
        flip = op(body, "flip", f"cmpi ne, {bit}, %zero")
        other = op(body, "other", f"xori {raw}, {const(1020)}")
        raw = op(body, "heads", f"select {flip}, {other}, {raw}")
    body.append(f"%task = arith.addi {raw}, %zero : i32")
    return (
        "\n".join(
            before
            + ["scf.for %launch_id = %site to %tasks step %sites : i32 {"]
            + ["  " + x for x in body]
        )
        + "\n"
    )


def specialize(path, name):
    if name not in CASES:
        return
    text = path.read_text()
    replace = '"scf.for %task = %site to %tasks step %sites : i32 {\\n"'
    assert text.count(replace) == 1
    path.write_text(text.replace(replace, repr(schedule(CASES[name][1:]))))
