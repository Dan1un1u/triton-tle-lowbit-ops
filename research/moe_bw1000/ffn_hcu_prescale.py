"""M207. Load per-row and per-channel FP32 scales ahead of the gfx936 K loop.

Keep the previously measured publish8 MMAC, address and LDS schedule. Leave
the full compiler epilogue in place, including address calculations. This
is a diagnostic to isolate exposed scale load latency from JIT rescheduling.
"""
from hashlib import sha256
import re

from ffn_hcu_banks import PUBLISH, SIGNATURE, allocate, match, edit as schedule

# Exact emitted large-tile branch. Refuse any change in input registers or
# scale-use order before treating the address calculations as invariant.
TEXT = {
    "gate": ("850173cdade6d20fe0902cfc9c34fa103bb10ed24eda775f3bdebb34b0fd6bb2",
             "965b6a232b3a6541889fa82d0d8b89a4ad777944356a8ba0edcd8ae389f5c225"),
    "down": ("2ac9f2a2938900d8ac4c72a2f8ea1c93305ab7093f60b2062b3d22ed2dd1121b",
             "b8e732dde32d0746e4516bb5d0f323967d6325b491525e6f1fec5acfe1cbcae6"),
}
BASE = ("original", "publish8")
CASES = {k: PUBLISH[k] for k in BASE}
# Operand selection, issue point. All variants have the same extra 24 VGPR.
CASES.update(reserve24=("", "head"), x_first=("x", "head"), w_first=("w", "head"),
             before_k=("xw", "head"), last_k=("xw", "drain"), block_k=("xw", "block"))
X_ID = {"gate": (18, 59, 60, 61), "down": (21, 22, 25, 26)}
W_OFFSETS = {64*i+4*j for i in range(4) for j in range(4)}
GATE_ROUTES = (69,67,65,71)


def gate_routes(branch):
    """Trace the source of each row-address dword in the original epilogue.

    Route values fit in 16 bits. The low half of a shift-left by two and
    an address addition depends on its low input and never on an earlier
    carry. SGPRs hold the common base address. The complete epilogue is
    independently hash-checked by the caller.
    """
    def regs(text):
        for a,b,c in re.findall(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b",text):
            if c: yield int(c)
            else: yield from range(int(a),int(b)+1)
    sources={v:{v} for v in range(256)}
    result=[]
    for j,line in enumerate(branch):
        if j in X_ID["gate"]:
            assert line.startswith("global_load_dword ")
            address=next(regs(line.partition(",")[2]))
            value,=sources[address]
            result.append(value)
            if len(result)==4: break
        if not line.startswith(("v_","global_load_dword ")): continue
        head,_,args=line.partition(",")
        dst=list(regs(head))
        src=list(regs(args))
        if head.startswith("v_lshlrev_b64"):
            assert len(dst)==len(src)==2 and args.strip().startswith("2,")
            src=src[:1]
        root=set().union(*(sources[r] for r in src))
        for reg in dst: sources[reg]=root
    assert tuple(result)==GATE_ROUTES, result
    return tuple(result)


def address_check(name):
    """Check the 512-lane relative index formula and all valid tail sizes."""
    assert name in TEXT
    for lane in range(512):
        a = (lane & 192) >> 2
        b = (lane & 48) >> 4
        assert not a & b and 0 <= (a|b) <= 51
        # Expert and 256-column group bases have zeroes in the low 8 bits.
        assert (a|b) + max(W_OFFSETS) == (a|b|max(W_OFFSETS)) < 256
        if name == "down":
            base = (lane & 15) | ((lane >> 4) & 16)
            assert 0 <= base < 32
            for valid in range(65,129):
                assert base+32 < valid
                for row in (base+64, base+96):
                    assert 0 <= (row if row < valid else 0) < valid
    if name == "gate":
        for route in range(65536):
            assert (route >> 1) & -4 == (route // 8) * 4


def prefetch(name, groups, first, positions):
    # [first,first+20) carries scale values across the loop. Scratch
    # addresses are not live at the loop head or the original epilogue.
    p, q, t = (f"v{first+i}" for i in (20,21,22))
    lines, target = [], {}

    def value(at, addr, base, offset=0):
        dst = first+len(target)
        target[at] = dst
        extra = f" offset:{offset}" if offset else ""
        lines.append(f"global_load_dword v{dst}, {addr}, s[{base}:{base+1}]" + extra)

    if "x" in groups:
        if name == "gate":
            # Valid route indices are int64 in [0,65536). At K entry their
            # low dwords are still live in these four VGPRs. The original
            # signed division by eight agrees exactly on this domain.
            for i, v in zip(X_ID[name], GATE_ROUTES, strict=True):
                lines += [f"v_lshrrev_b32_e32 {p}, 1, v{v}", f"v_and_b32_e32 {p}, -4, {p}"]
                value(i, p, 12)
        else:
            lines += [f"v_lshrrev_b32_e32 {p}, 4, v0", f"v_and_or_b32 {p}, {p}, 16, v65",
                      f"v_add_lshl_u32 {q}, s0, {p}, 2"]
            value(21, q, 12)
            value(22, q, 12, 128)
            for i, offset in ((25,64),(26,96)):
                lines += [f"v_add_u32_e32 {q}, {offset}, {p}",
                          f"v_cmp_gt_u32_e32 vcc, s24, {q}",
                          f"v_cndmask_b32_e32 {q}, 0, {q}, vcc",
                          f"v_add_lshl_u32 {q}, s0, {q}, 2"]
                value(i, q, 12)
    if "w" in groups:
        gate = name == "gate"
        a, b, block, expert = (74,84,20,3) if gate else (66,67,1,20)
        lines += [f"v_lshrrev_b32_e32 {p}, 2, v{a}", f"v_lshrrev_b32_e32 {q}, 4, v{b}",
                  f"v_or_b32_e32 {p}, {p}, {q}", f"v_add_u32_e32 {p}, s{block}, {p}",
                  f"v_mov_b32_e32 {t}, s{expert}"]
        if gate:
            lines += [f"v_mul_u32_u24 {t}, 3, {t}", f"v_lshlrev_b32_e32 {t}, 9, {t}"]
        else:
            lines += [f"v_lshlrev_b32_e32 {t}, 11, {t}"]
        lines.append(f"v_add_lshl_u32 {p}, {p}, {t}, 2")
        offsets = set()
        for i, x in positions.items():
            if i in X_ID[name]:
                continue
            m = re.search(r" offset:(\d+)$", x)
            at = int(m[1]) if m else 0
            assert at % 4 == 0
            offsets.add(at // 4)
            value(i, p, 14, at)
        assert offsets == W_OFFSETS
    assert len(target) == 4*("x" in groups)+16*("w" in groups)
    return lines, target


def edit(text, name, key):
    if key in BASE:
        return schedule(text, name, key)
    groups, issue = CASES[key]
    address_check(name)
    lines, start, end, label, ops = match(text,name)
    raw, details = schedule(text,name,"publish8")
    generated = raw.splitlines(keepends=True)
    assert generated[start-1] == lines[start-1]
    prefix = next(i for i in range(start,len(generated)) if generated[i].strip() == ops[-1])
    old = lines[end+1:]
    head = len(generated)-len(old)
    # Labels and comments are version specific. Both the producer
    # program and all scale consumers have to match the measured code.
    stop = next(i for i,line in enumerate(old) if line.startswith(".LBB") or line.strip()=="s_endpgm")
    assert generated[head:head+stop] == old[:stop]
    def live(x):
        return x.strip() and not x.strip().startswith((".", ";"))
    slots = [i for i in range(stop) if live(old[i])]
    dig = lambda xs: sha256("\n".join(x.strip() for x in xs if live(x)).encode()).hexdigest()
    assert (dig(lines[:start]),dig(old[:stop])) == TEXT[name]
    branch = [old[i].strip() for i in slots]
    positions = {i: x for i,x in enumerate(branch) if x.startswith("global_load_dword ")}
    assert len(positions)==20 and set(X_ID[name]).issubset(positions)
    if name=="gate":
        details["ordered_row_sources"]=list(gate_routes(branch))
    occupied = SIGNATURE[name][2]+12
    assert not any("vcc" in op for op in ops)
    loads, target = prefetch(name,groups,occupied,positions)
    assert len(target) <= 20
    assert all(x.startswith(("global_load_dword ", "v_")) for x in loads)
    # All preloads precede a guaranteed VM drain. A prefix copy can
    # overlap original loop loads, a drain copy only the last K slice.
    if issue == "block":
        loads.append("s_waitcnt vmcnt(0)")
    cursor = prefix+1 if issue=="drain" else start
    assert any(x.strip()=="s_waitcnt vmcnt(0)" for x in generated[cursor:head])
    assert not any("vcc" in x for x in generated[cursor:head])
    removed = 0
    # When original requests move, reduce VM thresholds to the number of
    # retained requests in the corresponding suffix. Include output stores.
    order = []
    for j, op in enumerate(branch):
        if j in positions:
            order.append(j)
            if j in target:
                dest = op.split(",")[0].split(" ")[1]
                generated[head+slots[j]] = f"\tv_mov_b32_e32 {dest}, v{target[j]}\n"
        elif op.startswith("buffer_store_"):
            order.append(j)
        elif op.startswith("s_waitcnt vmcnt("):
            cnt = int(op.partition("(")[2][:-1])
            assert cnt <= len(order)
            suffix = order[len(order)-cnt:]
            left = sum(i not in target for i in suffix)
            if not any(i not in target for i in order[:len(order)-cnt]):
                generated[head+slots[j]] = ""
                removed += 1
            else:
                generated[head+slots[j]] = f"\ts_waitcnt vmcnt({left})\n"
        else:
            assert not op.startswith(("buffer_", "global_", "flat_", "scratch_"))
    generated[cursor:cursor] = ["\t"+x+"\n" for x in loads]
    output = allocate("".join(generated),occupied,occupied+24)
    assert output.count("global_load_dword ") == raw.count("global_load_dword ")
    details.update(extra_registers=36, scale_recipe=key, moved=len(target),
                   removed_waits=removed, band=groups, load_cursor=issue)
    return output, details
