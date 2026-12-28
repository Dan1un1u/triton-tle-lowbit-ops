"""Inspect the code actually embedded in a BW1000 library, not a second compile.

Use with a trusted local build directory (run.json and pv_wave.so). Metadata
reports allocated resources. The reverse pass only estimates loop-local
liveness, ignoring values used solely by the epilogue and allocator constraints.
No timing attribution follows from a static instruction count.
"""
import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

MM_I = "v_mmac_i32_16x16x32_i8"
MM_F = "v_mmac_f32_16x16x16_f16"
FIELDS = (
    "vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
    "wavefront_size", "private_segment_fixed_size", "max_flat_workgroup_size",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registers(operand):
    found = set()
    for single, start, stop in re.findall(r"\bv(?:(\d+)|\[(\d+):(\d+)\])", operand):
        if single:
            found.add(int(single))
        else:
            found.update(range(int(start), int(stop)+1))
    return found


def pressure(rows):
    """Count the cyclic def/use set of the straight-line interior only."""
    pairs = []
    for _, ins in rows:
        op, _, args = ins.partition(" ")
        dest, _, sources = args.partition(",")
        writes = op.startswith(("v_", "ds_read", "ds_bpermute", "ds_swizzle", "global_load", "buffer_load"))
        if op.startswith(("v_cmp", "v_read")) or " lds" in args:
            writes = False
        pairs.append((registers(dest), registers(sources)) if writes else (set(), registers(args)))
    live = set()
    sizes = [0]*len(rows)
    for _ in range(3):
        last = live.copy()
        for i in range(len(rows)-1, -1, -1):
            kill, use = pairs[i]
            live.difference_update(kill)
            live.update(use)
            sizes[i] = len(live)
        if last == live:
            break
    assert live == last
    return dict(carried=len(live), peak=max(sizes), peak_at=sizes.index(max(sizes)),
                barrier_live=[sizes[i] for i, (_, r) in enumerate(rows) if r == "s_barrier"])


def summarize(body):
    counts = Counter(line.split()[0] for _, line in body)
    def positions(prefix):
        return [i for i, (_, line) in enumerate(body) if line.startswith(prefix)]
    m = positions("v_mmac")
    return dict(instructions=len(body), histogram=dict(sorted(counts.items())),
                mmac_at=[m[0], m[63], m[64], m[-1]] if len(m) >= 128 else [],
                barriers=positions("s_barrier"), shuffle=positions("ds_bpermute"),
                loop_vgpr=pressure(body))


def pv_bundle_order(body):
    """Group packed FMA by issued PV MMAC count for the A208 experiment.

    64 QK MMAC and 16 PV MMAC precede the earliest legal restore here.
    All four P fragments have been consumed by then. This describes
    program order, without making an assumption about pipe overlap.
    """
    pending=Counter()
    waits=Counter()
    mac=-64
    for _,instr in body:
        if instr.startswith(MM_I):
            mac+=1
        if mac>=16 and instr.startswith("v_pk_fma_f32"):
            pending[mac]+=1
        if mac>=16 and instr.startswith("s_wait"):
            waits[mac]+=1
    return dict(packed=[[i,j] for i,j in sorted(pending.items())],
                waits=[[i,j] for i,j in sorted(waits.items())])


def parse(metadata, disassembly, pages=False, mv=False):
    parts = metadata.split("amdhsa.kernels:", 1)[1].split("- .args:")
    data = {}
    for part in parts[1:]:
        name = re.search(r"^    \.name:\s+(\S+)", part, re.M).group(1)
        if ("wave_mv" if mv else "page_pair" if pages else "block127") not in name:
            continue
        if pages or mv:
            fields = (*FIELDS, "group_segment_fixed_size")
        else:
            fields = FIELDS
        data[name] = {field: int(re.search(r"\."+field+r":\s*(\d+)", part).group(1)) for field in fields}
    assert data
    symbols = re.split(r"^([0-9a-f]+) <([^>]+)>:\s*\n", disassembly, flags=re.M)
    for start, name, text in zip(symbols[1::3], symbols[2::3], symbols[3::3], strict=True):
        if name not in data:
            continue
        info = data[name]
        lines = []
        loops = []
        for line in text.splitlines():
            ins, sep, note = line.partition("//")
            if not sep:
                continue
            address = int(note.split(":")[0].strip(), 16)
            ins = " ".join(ins.strip().split())
            lines.append((address, ins))
            match = re.match(r"s_c?branch\w*\s+(\d+)", ins)
            if not match or int(match[1]) < 32768:
                continue
            origin = address + 4*(int(match[1])-65536+1)
            body = [(a, i) for a, i in lines if a >= origin]
            assert body[0][0] == origin
            if not any(i.startswith(MM_I) for a, i in body):
                continue
            stats = summarize(body)
            # In these one-slab schedules the interior has two transitions
            # with two barriers each. The protected loop can also share K,
            # but issues only one transition and uses FP16 PV.
            if len(stats["barriers"]) >= 4:
                if "ELi24535201ELb0ELb0ELi" in name and not (mv or pages):
                    stats["pv_groups"]=pv_bundle_order(body)
                loops.append(stats)
            elif any(i.startswith(MM_F) for a, i in body):
                info.setdefault("edge_loops", []).append(stats)
        if pages or mv:
            info["inner"] = summarize(lines)
        else:
            assert len(loops) == 1, (name, len(loops))
            info["inner"] = loops[0]
        info["wave_mmac"] = {key: sum(op.startswith(key) for _, op in lines) for key in (MM_I, MM_F)}
        info["pc"] = int(start, 16)
    assert all("inner" in record and record["wavefront_size"] == 64 for record in data.values())
    return data


def inspect(build, pages=False, mv=False, tail=False):
    build = build.resolve(strict=True)
    record = json.loads((build/"run.json").read_bytes())
    assert sum([mv,pages,tail]) <= 1
    so = "down_tail.so" if tail else "wave_mv.so" if mv else "page_pair.so" if pages else "pv_wave.so"
    assert record["binary"] == sha(build/so)
    image = record["image"]
    assert re.fullmatch(r"[\w.:/-]+@sha256:[0-9a-f]{64}", image)
    script = """
        set -euo pipefail
        export PATH=/opt/dtk/llvm/bin:/opt/dtk/aillvm/bin:$PATH
        cd /tmp
        llvm-objcopy --dump-section=.hip_fatbin=fat.o /src/pv_wave.so tmp.so
        target=$(clang-offload-bundler -list -type=o -input=fat.o | grep gfx936)
        test "$(echo "$target" | wc -l)" = 1
        clang-offload-bundler -unbundle -type=o -targets="$target" -input=fat.o -output=kernel.hsaco
        sha256sum kernel.hsaco
        llvm-readelf -n kernel.hsaco
        echo ----DEVICE----
        llvm-objdump --disassemble --mcpu=gfx936 kernel.hsaco
    """
    script = script.replace("pv_wave.so", so)
    output = subprocess.check_output(
        ["docker","run","--rm","--network","none","--pull","never",
         "--mount", f"type=bind,source={build},target=/src,readonly",
         "--entrypoint","bash",image,"-c",script], text=True)
    header, body = output.split("----DEVICE----\n")
    kernels = parse(header, body, pages, mv or tail)
    return dict(binary=record["binary"], source=record["source"], code_object=header.split()[0],
                image_digest=image.split("@")[1], kernels=kernels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pages", action="store_true")
    p.add_argument("--mv", action="store_true")
    p.add_argument("--tail", action="store_true")
    args = p.parse_args()
    result = inspect(args.build, args.pages, args.mv, args.tail)
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    for k, v in result["kernels"].items():
        r = v["inner"]
        print(k, v["vgpr_count"], v["private_segment_fixed_size"], r["instructions"], r["loop_vgpr"])
