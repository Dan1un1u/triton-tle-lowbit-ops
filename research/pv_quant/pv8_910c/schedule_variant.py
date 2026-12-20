"""Prepare an isolated copy for a scheduling-only A/B on the six-slot kernel.

WF moves the wait on MTE3 to the first write of hi/lo and uses an affine
instruction for the exact power-of-two residual scaling. WFU additionally
unrolls full revolutions of the six-slot ring using fixed event numbers.
Keep these variants separate from the candidate used in the model.
"""

import shutil
import sys
from pathlib import Path


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    if len(sys.argv) != 3 or sys.argv[1] not in ("WF", "WFU"):
        raise SystemExit("schedule_variant.py WF|WFU NEW_DIRECTORY")
    old = Path(__file__).resolve().parent
    dest = Path(sys.argv[2]).resolve()
    cfg = sys.argv[1]
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for segment in ("", "kernels"):
        (dest / segment).mkdir(parents=True, exist_ok=True)
        for p in (old / segment).glob("*"):
            if (
                p.is_file()
                and p.suffix in (".py", ".cce", ".h")
                and p.name != "schedule_variant.py"
            ):
                shutil.copyfile(p, dest / segment / p.name)

    vector = dest / "kernels" / "c8_paged_int8_pv_vector.cce"
    s = vector.read_text(encoding="utf8")

    def sub(a, b):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, b)

    if "W" in cfg:
        sub(
            """            if (j > 0)
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
""",
            "",
        )
        sub(
            """            vconv_f162s8f(hi, rounded,""",
            """            // MTE3 only owns hi/lo, so generate the next FP16 pair
            // in part/rounded before waiting for the previous write.
            if (j > 0)
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            vconv_f162s8f(hi, rounded,""",
        )
    if "F" in cfg:
        sub(
            """        auto *lo = hi + 8192;
""",
            """        auto *lo = hi + 8192;
        // Temporary reduction and broadcast are dead. Keep the FP16 mass
        // result at tmp[1152:1216] live for the normalization after packing.
        auto *res_scale = tmp;
        auto *res_add = tmp + 128;
        vector_dup(res_scale, static_cast<__fp16>(128.f), 1, 1, 1, 8, 0);
        vector_dup(res_add, static_cast<__fp16>(.5f), 1, 1, 1, 8, 0);
""",
        )
        sub(
            "vmuls(part, part, static_cast<__fp16>(128.f), 64, 1, 1, 8, 8);",
            "vmadd(part, res_scale, res_add, 64, 1, 1, 1, 8, 0, 0);",
        )
        sub(
            "            vadds(part, part, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);\n",
            "",
        )
    vector.write_bytes(s.encode("utf8"))
    if "U" in cfg:
        lower = dest / "kernels" / "lower_c8_paged_int8_pv.py"
        s = lower.read_text(encoding="utf8")
        sub(
            ' if event in ("p", "release") ',
            '\n        if event in ("p", "p_slot", "release")\n        ',
        )
        i = s.index('    body += (\n        "scf.for %band')
        j = s.index("    for k in range(DEPTH", i)
        s = (
            s[:i]
            + r"""    if DEPTH == 6:
        # A whole revolution of the steady-state ring uses fixed events.
        # Keep dynamic selection in the prologue and for incomplete turns.
        body += (
            "scf.for %band = %zero to %depth step %one : i32 {\n"
            + indent(run_qk(cube), "  ")
            + "}\n"
        )
        body += (
            "%rem = arith.remsi %bands, %depth : i32\n"
            "%limit = arith.subi %bands, %rem : i32\n"
            "scf.for %base = %depth to %limit step %depth : i32 {\n"
        )
        for i, (q, p) in enumerate(zip((2, 3, 4, 5, 6, 7), (8, 9, 10, 11, 13, 14))):
            offset = f"%depth_{i}" if i else "%zero"
            b = f"%steady_{i}"
            step = f"{b} = arith.addi %base, {offset} : i32\n"
            qk = synchronization("qk_slot", q, sending=cube)
            ps = synchronization("p_slot", p, sending=not cube)
            if cube:
                step += (
                    ps
                    + call(
                        "mix",
                        "%key",
                        "%value",
                        "%scratch",
                        "%site",
                        b,
                        "%kvhead",
                        "%visible",
                    )
                    + qk
                )
            else:
                step += (
                    qk
                    + call(
                        "probability",
                        "%scratch",
                        "%phase",
                        "%head_pair",
                        "%site",
                        b,
                        "%tile",
                        "%sub",
                        "%absolute",
                    )
                    + ps
                )
            body += indent(step, "  ")
        body += "}\n"
        begin = "%limit"
    else:
        begin = "%zero"
    body += (
        f"scf.for %band = {begin} to %bands step %one : i32 {{\n"
        + indent(main, "  ")
        + "}\n"
    )
"""
            + s[j:]
        )
        lower.write_bytes(s.encode("utf8"))


if __name__ == "__main__":
    main()
