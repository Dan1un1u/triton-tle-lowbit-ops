"""M204. Isolate the real cost of a second 24 KiB K64 panel on gfx936.

Only for the two byte-identified loops in ffn_hcu_banks.match(). The first
and last panels must remain at their original addresses. With disjoint
pages the publication barrier at the next loop head also retires the prior
readers. Never elide that barrier or the same-page drain fence.
"""
from collections import Counter
from hashlib import sha256
import re

from ffn_hcu_issue import DOT, registers

PAGE = 24 * 1024
EXTENT = 2 * PAGE
# Alternate pages, elide overwrite barrier, elide redundant wait, tail policy.
STUDIES = {
    "pad48": (False, False, False, "stream8"),
    "two48": (True, False, False, "stream8"),
    "join48": (True, True, False, "stream8"),
    "one48": (True, True, True, "stream8"),
    "weave48": (True, True, True, "stream16"),
    "post48": (True, True, True, "post8"),
}
FENCE = ["s_waitcnt lgkmcnt(0)", "s_barrier"]
PRELUDE = {
    "gate": "31c818e6836a95f65b106a622168e35d5deec4c5806d2980ad59a6d84a25f1af",
    "down": "cc168511f06afde90acaafd4c6ee0727a3a06ff0eef2c8ff8900d941ae883cb8",
}


def check_address_program(lines, ops, name):
    """Refuse drift in register definitions outside the identified loop."""
    need = set(re.findall(r"\b(v\d+) offset", " ".join(ops[8:16])))
    need.update(re.findall(r"ds_write\w+ (v\d+),", " ".join(ops[60:])))
    code = []
    mask = "s22" if name == "gate" else "s4"
    for i in reversed(range(len(lines))):
        x = lines[i].strip()
        m = re.match(r"v_\S+ (v\d+),", x)
        if m and m[1] in need:
            need.remove(m[1])
            need.update(re.findall(r"\bv\d+\b", x[m.end():]))
            code.append(x)
            if x.startswith("v_and_or_b32 "):
                assert (", " + mask + ",") in x
                load = next(t.strip() for t in reversed(lines[:i])
                            if t.strip().startswith("s_") and (" " + mask + ",") in t)
                assert load == f"s_movk_i32 {mask}, 0x438"
    assert need == {"v0"} and code
    digest = sha256("\n".join([load, *reversed(code)]).encode()).hexdigest()
    assert PRELUDE[name] == digest
    return digest


def coverage():
    """The inspected prelude's actual 512 address lanes, in units of bytes."""
    src, dst = Counter(), Counter()
    for lane in range(512):
        store = (lane << 4) ^ (lane & 56)
        selector = (lane & 48) >> 1
        x = (((lane << 2) & 0x438) | ((lane & 15) << 6)) ^ selector
        w = ((lane & 192) << 4) | (((lane << 2) & 56) ^ selector) | ((lane & 15) << 6)
        for base in (0, PAGE):
            for b in (store, store ^ 8):
                for offset_bytes in (0, 8192, 16384):
                    dst[base+b+offset_bytes] += 1
            for toggle in (0, 32):
                for offset_units in (0, 8, 16, 24):
                    src[base+(w^toggle)+offset_units*512] += 1
                for offset_units in (32, 36, 40, 44):
                    src[base+(x^toggle)+offset_units*512] += 1
    assert src.keys() == dst.keys() == set(range(0, EXTENT, 8))
    assert set(dst.values()) == {1}
    assert all(n == (2 if p % PAGE < 16384 else 4) for p, n in src.items())
    return dict(qwords=len(dst), writes_per_location=1, w_readers=2, x_readers=4)


def offset(op):
    """Only relocate LDS immediates. No arithmetic, register or swizzle change."""
    prefix, sep, end = op.partition(" offset")
    assert sep
    if op.startswith("ds_write_b64 "):
        assert end == ":16384"
        return prefix + " offset:" + str(16384 + PAGE)
    assert op.startswith(("ds_read2st64_b64 ", "ds_write2st64_b64 "))
    m = re.fullmatch(r"(?:0:(\d+) offset)?1:(\d+)", end)
    assert m
    lo, hi = int(m[1] or 0), int(m[2])
    if op.startswith("ds_read"):
        assert (lo, hi) in {(32, 36), (40, 44), (0, 8), (16, 24)}
    else:
        assert (lo, hi) == (0, 16)
    delta = PAGE // (64 * 8)
    assert hi * 512 < PAGE and (hi + delta) * 512 < EXTENT
    return f"{prefix} offset0:{lo+delta} offset1:{hi+delta}"


def pages(key, n):
    dual, joined, trim, _ = STUDIES[key]
    assert n in (12, 32) and (dual or not joined) and (joined or not trim)
    where = [(i & 1) if dual and i + 1 != n else 0 for i in range(n)]
    assert where[0] == where[-1] == 0
    # A head barrier completes writes from i-1 and reads from i-1.
    # If reads of i can alias writes to i+1, a second fence is required.
    answer = []
    latest = {0: 0}
    for i, (r, w) in enumerate(zip(where, where[1:])):
        assert latest[r] == i
        overwrite_barrier = not joined or i == n - 2
        if not overwrite_barrier:
            assert r != w and latest.get(w, -1) == i - 1
        answer.append((r, w, overwrite_barrier))
        latest[w] = i + 1
    assert latest[0] == n - 1
    return answer


def relocate(body, key, index, n):
    read, write, keep = pages(key, n)[index]
    _, _, trim, policy = STUDIES[key]
    assert body[:2] == FENCE and body.count("s_barrier") == 2
    end = body.index("s_barrier", 2)
    assert body[end-1:end+1] == FENCE
    src, tail = body[:end-1], body[end+1:]
    assert [i for i, x in enumerate(src) if x.startswith("ds_read")] == list(range(2, 10))
    assert not any(x.startswith("ds_write") for x in src)
    assert sum(x.startswith("ds_write") for x in tail) == 4
    assert all(x.startswith((DOT, "ds_write", "s_waitcnt vmcnt(")) for x in tail)
    # No LGKM operation is issued between the final LGKM zero and the old fence.
    drain = max(i for i, x in enumerate(src) if x == FENCE[0])
    assert drain >= 10 and all(x.startswith(DOT) for x in src[drain+1:])
    dots = [x for x in tail if x.startswith(DOT)]
    assert len(dots) == (16 if policy == "stream16" else 8)
    stores = [op for op in tail if op.startswith("ds_write")]
    touched = lambda items: set().union(*(registers(x) for x in items))
    assert not touched(stores).intersection(touched(dots))
    if read:
        src[2:10] = [offset(x) for x in src[2:10]]
    if write:
        tail = [offset(x) if x.startswith("ds_write") else x for x in tail]
    if policy == "post8":
        tail = [x for x in tail if not x.startswith(DOT)] + dots
    joint = FENCE if keep else ([] if trim else FENCE[:1])
    out = src + joint + tail
    def protected(seq):
        return [x for x in seq if x.startswith((DOT, "buffer_", "s_waitcnt vmcnt("))]
    if policy == "post8":
        for prefix in (DOT, "buffer_", "s_waitcnt vmcnt("):
            assert [x for x in out if x.startswith(prefix)] == [x for x in body if x.startswith(prefix)]
    else:
        assert protected(out) == protected(body)
    assert out.count("s_barrier") == 1 + int(keep)
    return out
