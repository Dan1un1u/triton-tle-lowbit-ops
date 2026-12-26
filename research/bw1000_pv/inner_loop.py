"""Attest MMAC and LDS placement inside the P127 hot loop of each DTK build.

The counts refer to the static body executed by one wave per 128 positions,
not elapsed cycles, request duration or data traffic.
"""

import argparse
import collections
import json
import re
from pathlib import Path

from isa import details


def analyze(path):
    d = details(path)
    sections = path.read_text().split("; -- Begin function ")[1:]
    result = []
    by_name = {k["label"]: k for k in d["kernels"]}
    for section in sections:
        name = section.splitlines()[0].strip()
        if name not in by_name or "8block127" not in name:
            continue
        kernel = by_name[name]
        loops = re.findall(
            r"^\.LBB\w+:[^\n]*Inner Loop[^\n]*\n((?:[^\n]*\n)*?)(?=^\.LBB|^\.Lfunc_end)", section, re.M
        )
        found = []
        for body in loops:
            raw = [
                r.strip()
                for r in body.splitlines()
                if r.startswith("\t") and r.strip() and not r.strip().startswith((".", ";"))
            ]
            ops = [r.split()[0] for r in raw]
            mma = "v_mmac_i32_16x16x32_i8"
            if ops.count(mma) != 128 or any(i.startswith("v_mmac_f32") for i in ops):
                continue

            def pos(op):
                return [i for i, r in enumerate(ops) if r.startswith(op)]

            indices = pos(mma)
            barriers = pos("s_barrier")
            # Inspect instructions around the handoff. The compiler may issue
            # independent operations between the last operand load and MMAC.
            boundaries = [-1, *barriers, len(raw)]
            intervals = []
            for a, b in zip(boundaries, boundaries[1:]):
                counts = collections.Counter(ops[a + 1 : b])
                intervals.append(
                    {
                        k: v
                        for k, v in sorted(counts.items())
                        if k
                        in (
                            mma,
                            "v_perm_b32",
                            "s_waitcnt",
                            "v_cvt_u32_f32",
                            "ds_read_b128",
                            "ds_write_b128",
                            "global_load_dwordx4",
                        )
                    }
                )
            found.append(
                dict(
                    instructions=len(raw),
                    histogram=dict(sorted(collections.Counter(ops).items())),
                    barriers=barriers,
                    mmac_at=[indices[0], indices[63], indices[64], indices[127]],
                    v_lds_at=pos("ds_read_b128"),
                    barrier_intervals=intervals,
                )
            )
        if len(found) == 1:
            result.append(
                dict(label=name, vgpr=kernel["NumVgprs"], scratch=kernel["ScratchSize"], **found[0])
            )
    if not result:
        raise ValueError("No unsplit P127 hot loop. Inspect assembly before interpreting.")
    return dict(assembly_sha256=d["assembly_sha256"], loops=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asm", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    r = analyze(a.asm)
    with a.output.open("x") as out:
        json.dump(r, out, indent=2)
        out.write("\n")
