"""Generate two isolated QK synchronization variants from the pinned mixed-core IR."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

MMA = "mma_tile_int8_t_to_int32_t_tb"
FIX = "flagos_qk_deq_k_f16"
AIC = "  func.func @token_prefill_carried_mix_aic("
AIV = "  func.func @token_prefill_carried_mix_aiv("
FORWARD = ("hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]",
           "hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]")
ENTER = "flagos_qk_enter_n_first"
LEAVE = "flagos_qk_restore_layout"
EXPECTED = "f0739bda2fbc26dab73133896a9992c23f0c098e8c30baee42c45cc86f8f2b77"


def parse_call(line, symbol):
    lhs, signature = line.split(" : (", 1)
    prefix = "func.call @" + symbol + "("
    assert lhs.lstrip().startswith(prefix) and lhs.endswith(")")
    indent = lhs[:len(lhs) - len(lhs.lstrip())]
    return indent, lhs.lstrip()[len(prefix):-1].split(", "), signature


def set_unit_flag(line, symbol, index):
    indent, args, signature = parse_call(line, symbol)
    assert args[index] == "%c0_i8", (symbol, args)
    args[index] = "%qk_unit_flag"
    return f"{indent}func.call @{symbol}({', '.join(args)}) : ({signature}"


def get_cast_source(lines, target):
    definition = next(x for x in reversed(lines) if x.lstrip().startswith(target + " = memref.cast "))
    return definition.split(" = memref.cast ", 1)[1].split(" : ", 1)[0]


def lower(source, unit_flag):
    aic, aiv = source.split(AIV, 1)
    lines = aic.splitlines()
    header, = (i for i, line in enumerate(lines) if line.startswith(AIC))
    end, = (i for i, line in enumerate(lines) if line == "    return")
    declaration, = (i for i, line in enumerate(lines)
                    if line.startswith(f"  func.func private @{FIX}("))
    attrs = lines[declaration].split(" attributes ", 1)[1].replace(", llvm.emit_c_interface", "")
    mmads = [i for i, line in enumerate(lines) if f"func.call @{MMA}(" in line]
    fixpipes = [i for i, line in enumerate(lines) if f"func.call @{FIX}(" in line]
    assert len(mmads) == len(fixpipes) == 6
    drop = set()
    for site, (m, f) in enumerate(zip(mmads, fixpipes)):
        assert m < f < (mmads[site + 1] if site + 1 < len(mmads) else end)
        assert tuple(line.strip() for line in lines[m+1:m+3]) == FORWARD
        _, mm, _ = parse_call(lines[m], MMA)
        _, fx, _ = parse_call(lines[f], FIX)
        assert mm[2:6] == ["%true", "%c128", "%c128", "%c128"]
        assert fx[6] == f"%kdeq_scratch_{site}"
        assert get_cast_source(lines[:m], mm[6]) == get_cast_source(lines[m+3:f], fx[0])
        if unit_flag:
            lines[m] = set_unit_flag(lines[m], MMA, -1)
            lines[f] = set_unit_flag(lines[f], FIX, 5)
            drop.update((m + 1, m + 2))

    output = []
    for i, line in enumerate(lines):
        if i in drop:
            continue
        if i == end:
            output.append(f"    func.call @{LEAVE}(%qk_layout_ctrl) : (i64) -> ()")
        if i == declaration:
            output.append(f"  func.func private @{ENTER}() -> i64 attributes {attrs}")
            output.append(f"  func.func private @{LEAVE}(i64) attributes {attrs}")
        output.append(line)
        if i == header:
            output.append(f"    %qk_layout_ctrl = func.call @{ENTER}() : () -> i64")
            if unit_flag:
                output.append("    %qk_unit_flag = arith.constant 3 : i8")
    return "\n".join(output) + "\n" + AIV + aiv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.baseline.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED
    variants = {}
    for name, flag in (("row-major", False), ("unitflag", True)):
        updated = lower(raw.decode("utf-8"), flag).encode("utf-8")
        (args.output / f"{name}.mlir").write_bytes(updated)
        variants[name] = sha256(updated).hexdigest()
    details = {"source_sha256": EXPECTED, "variants_sha256": variants,
               "qk_sites": 6, "mmad_and_fixpipe_unitflag": 3,
               "removed_m_to_fix_event_pairs": 6, "retained_fix_to_m": True}
    (args.output / "unitflag_ir.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()
