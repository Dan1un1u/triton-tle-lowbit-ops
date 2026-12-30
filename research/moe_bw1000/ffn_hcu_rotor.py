"""M206. Send W1, X1+X2, W2 through two alternating 16 KiB LDS regions.

Only applicable to the verified 128 x 256 x 64 gfx936 loop bodies used by
this lab. Every transfer has its own wait and workgroup fence. Sharing an
activation transfer does not share a row scale or change the reduction.
"""
from collections import Counter
import re

from ffn_hcu_banks import DEPTH, SIGNATURE, allocate, edit as old, match, move
from ffn_hcu_issue import DOT, registers
from ffn_hcu_pages import FENCE, check_address_program

# Slots for ongoing global reads, distance in K64, MMACs moved past one
# publication, schedule on the store path. First three are exact controls.
CASES = {key: DEPTH[key] for key in ("original", "publish8", "delay3")}
CASES.update(rotor2=(2, 2, 0, "end"), rotor3=(4, 3, 0, "end"),
             spread3=(4, 3, 0, "spread"), park3=(4, 3, 16, "spread"))
X = (8, 11, 12, 15)
W = (9, 10, 13, 14)


def layout(n):
    """Verify read-before-overwrite at every fence, including both ends."""
    assert n in (12, 32)
    trace = []
    last = {0: ("w", 0), 1: ("w", 0), 2: ("x", 0)}
    consumed, written = Counter(), Counter(last.values())

    def turn(read, write):
        # Workgroups may arrive in any order. Addresses transferred in
        # opposite directions in one interval must always be disjoint.
        assert not read.keys() & write.keys()
        assert read.keys() | write.keys() <= set(range(4))
        assert all(last[i] == addr for i, addr in read.items())
        for i in read:
            del last[i]
        assert not last.keys() & write.keys()
        consumed.update(read.values())
        written.update(write.values())
        last.update(write)
        trace.append((read, write))

    def w(i, p):
        return {p: ("w", i), p + 1: ("w", i)}

    turn(last.copy(), {})
    turn({}, w(1, 0))
    for i in range(1, n - 1, 2):
        a, b = (0, 2) if i % 4 == 1 else (2, 0)
        x = {b: ("x", i), b + 1: ("x", i + 1)}
        turn(w(i, a), x.copy())
        turn(x, w(i + 1, a))
        turn(w(i + 1, a), w(i + 2, b) if i + 2 < n - 1 else {})
    turn({}, {**w(n - 1, 0), 2: ("x", n - 1)})
    assert len(trace) == 3 * n // 2
    assert last == {0: ("w", n - 1), 1: ("w", n - 1), 2: ("x", n - 1)}
    for i in range(n):
        for what, count in (("w", 2), ("x", 1)):
            assert written[what, i] == count and consumed[what, i] == (count if i < n - 1 else 0)
    return trace


def relocate(line, kind, page):
    """page is in 8 KiB units. Relocate only the LDS immediate."""
    assert kind in ("w", "x") and page in (range(4) if kind == "x" else (0, 2))
    head, sep, tail = line.partition(" offset")
    assert sep
    if line.startswith("ds_write_b64 "):
        assert kind == "x" and tail == ":16384"
        return head + (" offset:" + str(page * 8192) if page else "")
    m = re.fullmatch(r"(?:0:(\d+) offset)?1:(\d+)", tail)
    assert m
    a, b = int(m[1] or 0), int(m[2])
    if line.startswith("ds_write2st64_b64 "):
        assert kind == "w" and (a, b) == (0, 16)
    else:
        assert line.startswith("ds_read2st64_b64 ")
        assert (a, b) in (((0, 8), (16, 24)) if kind == "w" else ((32, 36), (40, 44)))
    delta = 16 * page - (32 if kind == "x" else 0)
    assert 0 <= a + delta < b + delta < 64
    return head + (f" offset0:{a+delta}" if a + delta else "") + f" offset1:{b+delta}"


def remap(line, mapping):
    """Remap the second activation only, never an accumulator."""
    def one(m):
        a, b = int(m[1]), int(m[2])
        t = [mapping.get(i, i) for i in range(a, b + 1)]
        assert t == list(range(t[0], t[0] + len(t)))
        return f"v[{t[0]}:{t[-1]}]"
    return re.sub(r"v\[(\d+):(\d+)\]", one, line)


def audit(seq, ops, trace, regmap, *, extra=16):
    """Replay operands from the expanded assembly, not the builder's slots.

    Each LDS write is one 64-bit stripe from every lane per destination;
    each read names two displacement groups. Simulate FIFO wait counters
    for the all-buffer and all-DS sequences used here, and require every
    source register to hold the right panel and original fragment.
    """
    read, write = {}, {}
    vm, ds = [], []
    memory, issued = {}, {}
    interval = -1
    load = dot = 0
    refs = [op for op in ops if op.startswith(DOT)]
    inverse = {b: a for a, b in regmap.items()}
    assert len(inverse) == extra and extra in (16,24)

    def pages_of(line):
        if line.startswith("ds_write_b64 "):
            m = re.search(r"offset:(\d+)", line)
            value = int(m[1]) if m else 0
            assert value % 8192 == 0
            return (value // 8192,)
        values = [int(v) for v in re.findall(r"offset[01]:(\d+)", line)]
        if len(values) == 1:
            values.insert(0, 0)
        u, v = values
        assert 0 <= u < v < 64
        return (u // 16, v // 16)

    def finish():
        r, w = trace[interval]
        assert read == {k: 4 if item[0] == 'x' else 2 for k, item in r.items()}
        assert write == {k: 2 for k in w}
        read.clear()
        write.clear()

    for line in seq:
        if line == "s_barrier":
            assert not ds
            if interval >= 0:
                finish()
            interval += 1
        elif line.startswith("s_waitcnt "):
            mode, cnt = re.fullmatch(r"s_waitcnt (lgkmcnt|vmcnt)\((\d+)\)", line).groups()
            buf = ds if mode == "lgkmcnt" else vm
            del buf[:max(0, len(buf)-int(cnt))]
        elif line.startswith("buffer_load_"):
            k, part = divmod(load, 3)
            dst = registers(line.split(",")[0])
            assert len(dst) == 4
            for b, reg in enumerate(sorted(dst)):
                issued[reg] = (k+1, part, b)
            vm.append(dst)
            load += 1
        elif line.startswith("ds_write"):
            cols = re.findall(r"v\[(\d+):(\d+)\]", line)
            for j, (page, pair) in enumerate(zip(pages_of(line), cols, strict=True)):
                what, panel = trace[interval][1][page]
                write[page] = write.get(page, 0)+1
                start, end = map(int, pair)
                assert end == start+1
                for reg in (start, end):
                    assert not any(reg in req for req in vm)
                    assert issued[reg] == (panel, 0 if what == "x" else 1+j,
                                           2*(write[page]-1) + reg-start)
            ds.append(set())
        elif line.startswith("ds_read"):
            dest = registers(line.split(",")[0])
            p, q = pages_of(line)
            assert p == q
            what, panel = trace[interval][0][p]
            read[p] = read.get(p, 0)+1
            indices = X if what == "x" else W
            original = {inverse.get(t, t) for t in dest}
            idx, = [i for i in indices if registers(ops[i].split(",")[0]) == original]
            source = ops[idx]
            # Check displacements within the payload and the original
            # per-lane address register, independent of the selected page.
            def addr(x):
                at, args = x.split(", ", 1)[1].split(" offset", 1)
                disp = [int(v) for v in re.findall(r":(\d+)", args)]
                return at, tuple((([0]+disp)[-2:][j] % (16 if what == "x" else 32)) for j in (0, 1))
            assert addr(source) == addr(line)
            for reg in dest:
                memory[reg] = (panel, inverse.get(reg, reg))
            ds.append(dest)
        elif line.startswith(DOT):
            k, idx = divmod(dot, 32)
            ref = refs[idx]
            assert remap(line, inverse) == ref
            for reg in registers(", ".join(line.split(", ")[1:3])):
                assert not any(reg in req for req in ds)
                assert memory[reg] == (k, inverse.get(reg, reg))
            dot += 1
    finish()
    assert not vm and interval == len(trace)-1 and dot*3 == load*32
    assert ds == [set()]*4  # Current page drained at the original epilogue.
    return dot


def edit(text, name, key):
    if key in DEPTH:
        return old(text, name, key)
    banks, lead, delayed, policy = CASES[key]
    sig, first, free, n = SIGNATURE[name]
    trace = layout(n)
    lines, begin, end, _, ops = match(text, name)
    prelude = check_address_program(lines[:begin], ops, name)
    x2 = free + (banks - 1) * 12
    regmap = {}
    for j, idx in enumerate(X):
        m = re.match(r"ds_read2st64_b64 v\[(\d+):(\d+)\],", ops[idx])
        assert m and int(m[2]) == int(m[1]) + 3
        regmap.update({int(m[1]) + k: x2 + 4*j + k for k in range(4)})
    assert len(regmap) == 16 and max(regmap) < free
    base_dots = [x for x in ops if x.startswith(DOT)]
    second_dots = [remap(x, regmap) for x in base_dots]
    assert len(base_dots) == 32
    assert not any(x == y for x, y in zip(base_dots, second_dots, strict=True))
    assert all(x.split(", ")[0::2] == y.split(", ")[0::2]
               for x, y in zip(base_dots, second_dots, strict=True))
    sample = [0, 1, 2, 3, 6, 7] + ([16, 36, 37] if name == "gate" else [16, 17, 18])
    stores = [x for x in ops[60:] if x.startswith("ds_write")]
    xs = [x for x in stores if x.startswith("ds_write_b64 ")]
    ws = [x for x in stores if x.startswith("ds_write2st64_b64 ")]
    assert len(xs) == len(ws) == 2
    state = {}
    read_ids = []
    sent = set()
    last = 0

    def change(x, i):
        b = (i-1) % banks
        return move(x, first, first if b == 0 else free + 12*(b-1))

    def fetch(i):
        nonlocal last
        if i >= n:
            return []
        assert i == last + 1
        b = (i-1) % banks
        assert b not in state
        state[b] = {"x": i, "w": i}
        last = i
        read_ids.append(i)
        return [change(ops[j], i) for j in sample]

    def put(i, kind, page):
        b = (i-1) % banks
        assert state[b].pop(kind) == i
        if not state[b]:
            del state[b]
        assert (kind, i) not in sent
        sent.add((kind, i))
        # X loads precede both W loads in every packet. Count precisely
        # the newer VMEM requests at the time of the first store.
        slack = 3 * (last - i) + (2 if kind == "x" else 0)
        assert 0 <= slack < 15
        return [f"s_waitcnt vmcnt({slack})"] + [
            relocate(change(x, i), kind, page) for x in (xs if kind == "x" else ws)]

    def read(i, page, kind, other=False):
        line = relocate(ops[i], kind, page)
        return remap(line, regmap) if other else line

    def publish(st, dots):
        assert len(st) == 3 and len(dots) in (0, 8, 16)
        if policy == "end":
            return dots + st
        t = len(dots) // 2
        return st[:2] + dots[:t] + st[2:] + dots[t:]

    def start_pair(j, a, tail):
        # The preceding K dot's last half uses only the high W
        # registers. Read the low half of W[j] before the carry.
        b = 2 - a
        r = [read(i, a, "w") for i in W]
        assert len(tail) == (0 if j == 1 else delayed)
        if tail:
            assert set.union(*(registers(x) for x in r[:2])).isdisjoint(
                set.union(*(registers(x) for x in tail)))
        return (FENCE + r[:2] + publish(put(j, "x", b), tail[:8]) +
                publish(put(j+1, "x", b+1), tail[8:]) + r[2:])

    def pair(j):
        a = 0 if j % 4 == 1 else 2
        b = 2 - a
        # W[j] is available. Load both activations. The first two
        # reads supply rows needed for the low K32 half; the next two
        # supply its high half. The other four will be used after B.
        part = (FENCE + [read(k, b, "x") for k in X] +
                [read(k, b+1, "x", True) for k in X] + fetch(j+lead))
        part += ["s_waitcnt lgkmcnt(6)"] + base_dots[:16]
        part += ["s_waitcnt lgkmcnt(4)"] + base_dots[16:24]
        part += publish(put(j+1, "w", a), base_dots[24:])
        # The second activation is ready. Load the corresponding W.
        part += FENCE + [read(k, a, "w") for k in W] + fetch(j+1+lead)
        part += ["s_waitcnt lgkmcnt(2)"] + second_dots[:16] + ["s_waitcnt lgkmcnt(0)"]
        if j + 2 < n-1:
            tail = second_dots[32-delayed:]
            head = second_dots[16:32-delayed]
            part += publish(put(j+2, "w", b), head)
            part += start_pair(j+2, b, tail)
        else:
            # Final drain, restore the original full page for the
            # compiler epilogue, which still computes the very last dot.
            part += second_dots[16:] + FENCE
            part += put(n-1, "x", 2) + put(n-1, "w", 0)
        return part

    # Panel zero was loaded by the original compiler. Load the first
    # global packet before this barrier, just as in the lead controls.
    pre = sum((fetch(i) for i in range(1, lead)), []) + FENCE + ops[8:16] + fetch(lead)
    pre += [x for x in ops[16:58] if x.startswith(("s_waitcnt lgkmcnt", DOT))]
    assert pre[-8:] == base_dots[-8:] and sum(x.startswith(DOT) for x in pre) == 32
    pre += FENCE + put(1, "w", 0) + start_pair(1, 0, [])
    cycles = []
    for j in range(1, n-3, 4):
        cycles.append(pair(j) + pair(j+2))
    assert len(cycles) == (n-4)//4 and all(c == cycles[0] for c in cycles)
    assert last == n - 4 + lead
    control = ["s_cmpk_lt_u32 s21, " + hex(64*(last-1)), ops[-1]]
    loop = cycles[0] + control
    drain = pair(n-3)
    seq = pre + loop*len(cycles) + drain
    assert not state and len(sent) == 2*(n-1) and read_ids == list(range(1, n))
    assert [x for x in seq if x.startswith(DOT)] == base_dots + (base_dots+second_dots)*((n-2)//2)
    assert seq.count("s_barrier") == len(trace)
    assert seq.count(ops[16]) == n-1
    assert sum(x.startswith("buffer_load_") for x in seq) == 3*(n-1)
    assert sum(x.startswith("ds_read") for x in seq) == 8*(n-1)
    assert sum(x.startswith("ds_write") for x in seq) == 4*(n-1)
    assert seq[-3] == "s_waitcnt vmcnt(0)"
    assert audit(seq, ops, trace, regmap) == 32*(n-1)
    lines[begin:end+1] = (["\t"+x+"\n" for x in pre] + [lines[begin]] +
                          ["\t"+x+"\n" for x in loop+drain])
    result = allocate("".join(lines), free, x2+16)
    assert result.count(DOT) == text.count(DOT)+192
    return result, dict(loop=sig, prelude=prelude, panels=n, banks=banks, distance=lead,
                        main_mmac=32*(n-1), loads=3*(n-1), published=2*(n-1),
                        fences=len(trace), extra_registers=x2+16-free, rotor=key)
