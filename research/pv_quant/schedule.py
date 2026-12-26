"""Research-only scheduling pass on this kernel's generated LLVM IR for ivcore11.

Separate SME destinations within the existing 64KiB allocation for Q512.
Fail closed on an unrecognized lowering. Never write to the compiler installation.
"""

import hashlib
import re
import tempfile
from pathlib import Path


def transform(llir, edge, alu_fence=False):
    if not __debug__:
        raise RuntimeError("IR validation requires Python checks enabled")
    assert edge == 2
    lines = llir.splitlines()
    pairs = [
        i
        for i, l in enumerate(lines)
        if "call void @llvm.bi.sme.load.16x1b64.colxfb8(" in l
    ]
    k, v = pairs[:2]
    assert len(pairs) >= 3 and v > k

    def parts(i):
        sm, desc, go = re.search(
            r"colxfb8\(i32 (%\w+), <4 x i32> (%\w+), i32 (%\w+), i32 0\)", lines[i]
        ).groups()
        assert (
            "waitcnt(i64 8)" in lines[i + 1]
            and "waitcnt(i64 12)" in lines[i - 6]
            and "sl.barrier.alu" in lines[i - 5]
        )
        return sm, desc, go

    sm, kdesc, go = parts(k)
    sm2, vdesc, go2 = parts(v)
    assert sm == sm2 and go == go2 and kdesc != vdesc
    iv = next(i for i, l in enumerate(lines[:k]) if f"phi i64 [ {edge}, %.lr.ph ]" in l)
    pre = iv - 3
    assert "br label" in lines[pre]
    assert "%2, i64 " in lines[k - 7] and "%4, i64 " in lines[v - 7]
    assert (
        lines[v - 7].split("i64 ")[-1].split(",")[0]
        == lines[k - 7].split("i64 ")[-1].split(",")[0]
    )
    off = lines[v - 7].split("i64 ")[-1].split(",")[0]
    kv = "%pvgroup"

    def emit(tag, src, addr, offset):
        return f"""
  %{tag}ptr = getelementptr i8, ptr addrspace(1) {src}, i64 {offset}
  %{tag}addr = ptrtoint ptr addrspace(1) %{tag}ptr to i64
  %{tag}a = insertelement <2 x i64> poison, i64 %{tag}addr, i64 0
  %{tag}b = bitcast <2 x i64> %{tag}a to <4 x i32>
  %{tag}c = shufflevector <4 x i32> %{tag}b, <4 x i32> <i32 poison, i32 poison, i32 -1, i32 128>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  tail call void @llvm.bi.sme.load.16x1b64.colxfb8(i32 {addr}, <4 x i32> %{tag}c, i32 {go}, i32 0)
"""

    # Q is live in registers before the loop. K and V share the same xor layout.
    assert "i32 16384)" in llir
    vloads = [
        i
        for i in range(v, pairs[2])
        if " = load <4 x i8>, ptr addrspace(3)" in lines[i]
    ]
    assert len(vloads) == 64, len(vloads)
    gather = [
        i
        for i in range(v, vloads[0])
        if "call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)" in lines[i]
    ]
    assert len(gather) == 1
    assert edge % 2 == 0
    # Two 32-KiB segments, each made of 16 KiB of K plus 16 KiB of V.
    # All eight scales stay inside the warp, so there is no gather scratch.
    head = (
        lines[k - 6]
        + "\n"
        + lines[k - 5]
        + f"""
  %pvgroup = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %pvtid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %pv0h = add i32 {kv}, {edge * 2}
  %pv0off = shl i32 %pv0h, 14
  %pv0ext = zext i32 %pv0off to i64
  %pvsval = add i32 {sm}, 16384
"""
        + emit("pvseed", "%2", sm, "%pv0ext")
        + emit("pvsv", "%4", "%pvsval", "%pv0ext")
    )
    lines[k] = lines[k - 6] = lines[k - 5] = ""
    lines[v] = lines[v - 6] = lines[v - 5] = lines[v + 1] = ""
    assert "barrier.cta" in lines[k + 2]
    # The sync before the current tile also protects the retired buffer.
    lines[k + 1] = lines[k + 1].replace("i64 8", "i64 12")
    before = f"""
  %pvix = trunc i64 {off} to i32
  %pvdst = and i32 %pvix, 32768
  %pvnbase = xor i32 %pvdst, 32768
  %pvvdst = add i32 %pvdst, 16384
  %pvnk = add i32 %pvnbase, {sm}
  %pvnval = add i32 %pvnk, 16384
  %pvnxt = add i64 {off}, 32768
"""
    kloads = [
        i for i in range(k, v) if " = load <4 x i8>, ptr addrspace(3)" in lines[i]
    ]
    assert len(kloads) == 64

    def shared_ptr(i):
        return re.search(r"addrspace\(3\) (%\w+)", lines[i])[1]

    assert [shared_ptr(i) for i in kloads] == [shared_ptr(i) for i in vloads]
    for j, i in enumerate(kloads + vloads):
        ptr = shared_ptr(i)
        delta = "%pvdst" if j < 64 else "%pvvdst"
        before += (
            f"  %pvptr{j} = getelementptr i8, ptr addrspace(3) {ptr}, i32 {delta}\n"
        )
        lines[i] = lines[i].replace(f" {ptr},", f" %pvptr{j},")
    lines[k] += before
    start = k + 2
    lines[start] += emit("pvnextkey", "%2", "%pvnk", "%pvnxt")
    lines[v] += emit("pvnextval", "%4", "%pvnval", "%pvnxt")
    end = next(i for i in range(vloads[-1], pairs[2]) if "br i1 %exitcond" in lines[i])
    assert "sl.waitcnt(i64 12)" in "\n".join(lines[end : pairs[2]])
    lines[pre] = head + lines[pre]
    # Use the MMA lane replication to exchange row scales within a warp.
    if alu_fence:
        # The only inter-warp scratch traffic at the gather has been replaced
        # by warp shuffles. Preserve the scheduling boundary to bound live
        # registers. The tile-level wait and CTA barrier above remain in place.
        lines[gather[0]] = "  tail call void @llvm.bi.sl.barrier.alu()"
    swap(lines, v, vloads[0], gather[0])
    return "\n".join(lines) + "\n"


def swap(lines, v, stop, sync):
    # A reduction result for each row is replicated over 16 lanes.
    # Choose one of four registers per lane, then read the same four
    # source subgroups as the row permutation in the Triton kernel.
    stores = [
        i
        for i in range(v, stop)
        if "store float " in lines[i] and "addrspace(3)" in lines[i]
    ]
    loads = [i for i in range(v, stop) if "= load float, ptr addrspace(3)" in lines[i]]
    assert len(stores) == len(loads) == 8
    tid = "%pvtid"
    init = f"""
  %pv0x = and i32 {tid}, 1
  %pv1x = and i32 {tid}, 2
  %pvq0 = icmp ne i32 %pv0x, 0
  %pvq1 = icmp ne i32 %pv1x, 0
  %pvq2 = lshr i32 {tid}, 4
  %pvq3 = and i32 %pvq2, 3
"""
    for j in range(4):
        init += f"  %pvsrc{j} = add i32 %pvq3, {16 * j}\n"
    for g in range(2):
        a, b, c, d = [
            re.search(r"store float (%\w+)", lines[i])[1]
            for i in stores[4 * g : 4 * g + 4]
        ]
        init += f"""  %pva{g} = select i1 %pvq0, float {b}, float {a}
  %pvb{g} = select i1 %pvq0, float {d}, float {c}
  %pvc{g} = select i1 %pvq1, float %pvb{g}, float %pva{g}
  %pvd{g} = bitcast float %pvc{g} to i32
"""
    for i in stores:
        lines[i] = ""
    lines[sync] = init + lines[sync]
    for j, i in enumerate(loads):
        dest = lines[i].split("=")[0].strip()
        lines[i] = (
            f"  %pvload{j} = tail call i32 @llvm.bi.slb.shfl.idx.b32.i32(i32 %pvd{j // 4}, i32 %pvsrc{j % 4})\n  {dest} = bitcast i32 %pvload{j} to float"
        )


# Both TP workers JIT the same code. Give each its own private files in the
# disposable container. Never truncate a file that the other worker may read.
_WORKDIR = Path(tempfile.mkdtemp(prefix="t150_pv_"))


def _ir_path(src):
    path = _WORKDIR / (hashlib.sha256(src.encode()).hexdigest() + ".llir")
    if not path.exists():
        path.write_text(src, encoding="utf-8")
    if path.read_text(encoding="utf-8") != src:
        raise RuntimeError("IR override content mismatch")
    return str(path)


def override(k, edge, alu_fence=False):
    assert k.metadata.shared == 65536
    return _ir_path(transform(k.asm["llir"], edge, alu_fence))


def bf_schedule(llir, first_page=0):
    """Schedule the original BF16 baseline for a matched-pipeline control only."""
    lines = llir.splitlines()
    k = next(
        i
        for i, l in enumerate(lines)
        if "call void @llvm.bi.sme.load.16x1b64.colxfb8(" in l
    )
    v = next(
        i
        for i, l in enumerate(lines)
        if "call void @llvm.bi.sme.load.16x1b64.colxfb16(" in l
    )
    assert "colxfb16" in lines[v + 1] and "sl.waitcnt(i64 8)" in lines[v + 2]
    pre = (
        next(
            i
            for i, l in enumerate(lines[:k])
            if f"phi i64 [ {first_page}, %.lr.ph ]" in l
        )
        - 3
    )
    assert "br label" in lines[pre]
    assert "%1, i64 " in lines[k - 7]
    assert "sl.waitcnt(i64 12)" in lines[k - 6] and "sl.barrier.alu" in lines[k - 5]
    assert "sl.waitcnt(i64 12)" in lines[v - 6] and "sl.barrier.alu" in lines[v - 5]
    sm, _, go = re.search(
        r"colxfb8\(i32 (%\w+), <4 x i32> (%\w+), i32 (%\w+), i32 0\)", lines[k]
    ).groups()
    off = lines[k - 7].split("i64 ")[-1].split(",")[0]
    kv = re.search(r"(%\d+) = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y\(", llir)[
        1
    ]

    def issue(tag, offset):
        return f"""
  %{tag}ptr = getelementptr i8, ptr addrspace(1) %1, i64 {offset}
  %{tag}addr = ptrtoint ptr addrspace(1) %{tag}ptr to i64
  %{tag}a = insertelement <2 x i64> poison, i64 %{tag}addr, i64 0
  %{tag}b = bitcast <2 x i64> %{tag}a to <4 x i32>
  %{tag}c = shufflevector <4 x i32> %{tag}b, <4 x i32> <i32 poison, i32 poison, i32 -1, i32 128>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  tail call void @llvm.bi.sme.load.16x1b64.colxfb8(i32 {sm}, <4 x i32> %{tag}c, i32 {go}, i32 0)
"""

    sync = next(
        i for i in range(v, len(lines)) if "barrier.cta.sync.aligned.all" in lines[i]
    )
    end = next(i for i in range(sync, len(lines)) if "br i1 %exitcond" in lines[i])
    head = (
        lines[k - 6]
        + "\n"
        + lines[k - 5]
        + f"""
  %pv0off = shl i32 {kv}, 14
  %pv0ext = zext i32 %pv0off to i64
"""
        + issue("pvseed", "%pv0ext")
    )
    if first_page:
        head = head.replace(
            f"%pv0off = shl i32 {kv}, 14",
            f"%pvlocalgroup = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()\n  %pvfirst = add i32 %pvlocalgroup, {first_page * 2}\n  %pv0off = shl i32 %pvfirst, 14",
        )
    for j in range(2):
        old = re.search(r"colxfb16\(i32 (%\w+),", lines[v + j])[1]
        head += f"  %pvVSm{j} = add i32 {old}, 32768\n"
        lines[v + j] = lines[v + j].replace(f"i32 {old},", f"i32 %pvVSm{j},")
    vloads = [
        i
        for i in range(sync, end)
        if any(
            " = load <2 x " + t + ">, ptr addrspace(3)" in lines[i]
            for t in ("half", "bfloat")
        )
    ]
    assert len(vloads) == 128
    for j, i in enumerate(vloads):
        ptr = re.search(r"addrspace\(3\) (%\w+)", lines[i])[1]
        alt = f"%pvVptr{j}"
        head += f"  {alt} = getelementptr i8, ptr addrspace(3) {ptr}, i32 32768\n"
        lines[i] = lines[i].replace(f" {ptr},", f" {alt},")
    lines[k] = lines[k - 6] = lines[k - 5] = lines[v - 6] = lines[v - 5] = lines[
        v + 2
    ] = ""
    lines[sync] = (
        "  tail call void @llvm.bi.sl.waitcnt(i64 12)\n"
        + lines[sync]
        + f"\n  %pvnxt = add i64 {off}, 32768"
        + issue("pvnext", "%pvnxt")
    )
    lines[pre] = head + lines[pre]
    return "\n".join(lines) + "\n"


class BfPipeline:
    def __init__(self, base):
        self.fn = base._prefill
        self._prefill = self
        self.path = None

    def __getitem__(self, grid):
        def wrapper(*args, **kw):
            if self.path is None:
                orig = self.fn.warmup(*args, **kw, grid=grid)
                assert orig.metadata.shared == 65536
                src = bf_schedule(orig.asm["llir"])
                self.path = _ir_path(src)
            return self.fn[grid](*args, **kw, ir_override=self.path)

        return wrapper
