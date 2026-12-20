"""Build a pipelined K512 MIX schedule under the verified C8 prefill ABI."""

import sys
from hashlib import sha256
from pathlib import Path
from textwrap import indent

PIN = "32d2e5da07e29d6cbe7e91213a14c0c44cb7156ab01cf766bde1f3107344ec60"
GM = "#hivm.address_space<gm>"
PREFIX = "flagos_paged_pv_"
VIEWS = {
    "%query": (3, "i8"),
    "%key": (4, "i8"),
    "%value": (5, "bf16"),
    "%qscale": (6, "f32"),
    "%vscale": (7, "f32"),
    "%scratch": (11, "i8"),
    "%phase": (12, "bf16"),
    "%output": (13, "f32"),
    "%flags": (14, "f32"),
}
DEPTH = 3  # injected by run.py
OPS = {
    "cube_begin": ("AIC", ("%query", "i32", "i32"), "i64"),
    "qk": ("AIC", ("%key", "%scratch", "i32", "i32", "i32", "i32"), "()"),
    "mix": ("AIC", ("%key", "%value", "%scratch", "i32", "i32", "i32", "i32"), "()"),
    "product": (
        "AIC",
        ("%value", "%phase", "%scratch", "i32", "i32", "i32", "i32"),
        "()",
    ),
    "cube_end": ("AIC", ("i64",), "()"),
    "vector_begin": ("AIV", ("%qscale", "%vscale", "i32", "i32", "i32"), "()"),
    "probability": (
        "AIV",
        ("%scratch", "%phase", "i32", "i32", "i32", "i32", "i32", "i32"),
        "()",
    ),
    "add": ("AIV", ("%scratch", "i32", "i32", "i32"), "()"),
    "output": (
        "AIV",
        ("%output", "%flags", "%scratch", "i32", "i32", "i32", "i32"),
        "()",
    ),
}


def types_for(keys):
    return ", ".join(
        f"memref<?x{VIEWS[key][1]}, strided<[?], offset: ?>, {GM}>"
        if key in VIEWS
        else key
        for key in keys
    )


def declarations():
    result = []
    for name, (core, args, output) in OPS.items():
        attrs = (
            f"hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<{core}>"
        )
        if any(key in VIEWS for key in args):
            attrs += ", llvm.emit_c_interface, memref.enable_ptr_interface = false"
        returns = f" -> {output}" if output != "()" else ""
        result.append(
            f"  func.func private @{PREFIX}{name}({types_for(args)}){returns} attributes {{{attrs}}}"
        )
    return "\n".join(result)


def call(name, *args, result=None):
    _, signature, output = OPS[name]
    assert len(signature) == len(args)
    assignment = f"{result} = " if result else ""
    return f"{assignment}func.call @{PREFIX}{name}({', '.join(args)}) : ({types_for(signature)}) -> {output}\n"


def view(name):
    arg, dtype = VIEWS[name]
    static = f"memref<1x{dtype}, strided<[1], offset: ?>, {GM}>"
    return (
        f"{name}_base = memref.reinterpret_cast %arg{arg} to offset: [%index], sizes: [1], strides: [1]"
        f" : memref<?x{dtype}, {GM}> to {static}\n"
        f"{name} = memref.cast {name}_base : {static} to {types_for((name,))}\n"
    )


def synchronization(event, first, second=None, *, sending, even="%even"):
    core, pipe = (
        ("VECTOR", "PIPE_MTE3") if event in ("p", "release") else ("CUBE", "PIPE_FIX")
    )
    receiver = "CUBE" if core == "VECTOR" else "VECTOR"
    op = "sync_block_set" if sending else "sync_block_wait"
    label = core if sending else receiver
    base = " ffts_base_addr = %arg0" if sending else ""
    instruction = f"hivm.hir.{op}[<{label}>, <{pipe}>, <PIPE_MTE2>] flag = %event_"
    message = lambda suffix: instruction + str(suffix) + base + "\n"
    if event in ("qk", "p", "pv"):
        rem = "%parity" if even == "%even" else even[:-5] + "_parity"
        if DEPTH == 3:
            codes = {"qk": (4, 5, 6), "p": (8, 11, 7), "pv": (9, 10, 13)}[event]
        else:
            # A PV tail can reuse slot i's QK event after both Vector lanes
            # finish QK consumption and return its P-ready signal. Release
            # (event 12) still synchronizes successive query tiles.
            codes = (
                (8, 9, 10, 11, 13, 14, 15) if event == "p" else (2, 3, 4, 5, 6, 7, 1)
            )

        def choose(lo, hi):
            if hi - lo == 1:
                return message(codes[lo])
            split = (lo + hi) // 2
            test = f"{even}_{event}_lt_{split}"
            return (
                f"{test} = arith.cmpi slt, {rem}, %depth_{split} : i32\nscf.if {test} {{\n"
                + indent(choose(lo, split), "  ")
                + "} else {\n"
                + indent(choose(split, hi), "  ")
                + "}\n"
            )

        return choose(0, DEPTH)

    if second is None:
        return message(first)
    return (
        f"scf.if {even} {{\n"
        + indent(message(first), "  ")
        + "} else {\n"
        + indent(message(second), "  ")
        + "}\n"
    )


def run_qk(cube):
    sync = synchronization("qk", 4, 5, sending=cube)
    parity = "%parity = arith.remsi %band, %depth : i32\n%even = arith.cmpi eq, %parity, %zero : i32\n"
    if cube:
        return (
            parity
            + call("qk", "%key", "%scratch", "%site", "%band", "%kvhead", "%visible")
            + sync
        )
    return (
        parity
        + sync
        + call(
            "probability",
            "%scratch",
            "%phase",
            "%head_pair",
            "%site",
            "%band",
            "%tile",
            "%sub",
            "%absolute",
        )
        + synchronization("p", 8, 11, sending=True)
    )


def run_pv(cube, band):
    parity_name = f"{band}_parity"
    even = f"{band}_even"
    parity = f"{parity_name} = arith.remsi {band}, %depth : i32\n{even} = arith.cmpi eq, {parity_name}, %zero : i32\n"
    if band == "%previous":
        if not cube:
            return ""
        return (
            parity
            + synchronization("p", 8, 11, sending=False, even=even)
            + call(
                "product",
                "%value",
                "%phase",
                "%scratch",
                "%site",
                band,
                "%kvhead",
                "%visible",
            )
        )
    if cube:
        return (
            parity
            + synchronization("p", 8, 11, sending=False, even=even)
            + call(
                "product",
                "%value",
                "%phase",
                "%scratch",
                "%site",
                band,
                "%kvhead",
                "%visible",
            )
            + synchronization("pv", 9, 10, sending=True, even=even)
        )
    return (
        parity
        + synchronization("pv", 9, 10, sending=False, even=even)
        + call("add", "%scratch", "%site", band, "%sub")
    )


def per_tile(cube):
    body = """%kvhead = arith.divsi %task, %tasks_per_kv : i32
%within = arith.remsi %task, %tasks_per_kv : i32
%lane = arith.remsi %within, %head_pairs_per_kv : i32
%head_base = arith.muli %kvhead, %head_pairs_per_kv : i32
%head_pair = arith.addi %head_base, %lane : i32
%forward = arith.divsi %within, %head_pairs_per_kv : i32
%reverse = arith.subi %last_tile, %forward : i32
%second_kv = arith.cmpi ne, %kvhead, %zero : i32
%tile = arith.select %second_kv, %reverse, %forward : i32
%query_start = arith.muli %tile, %tile_tokens : i32
%absolute = arith.addi %prefix, %query_start : i32
%visible = arith.addi %absolute, %tile_tokens : i32
%ceiling = arith.addi %visible, %band_round : i32
%bands = arith.divsi %ceiling, %band_keys : i32
"""
    if cube:
        body += call("cube_begin", "%query", "%tile", "%head_pair", result="%old_ctrl")
    else:
        body += call(
            "vector_begin", "%qscale", "%vscale", "%tile", "%head_pair", "%sub"
        )
    main = run_qk(cube)
    if cube:
        start = "%previous = arith.subi %band, %depth : i32\n"
        prior = run_pv(True, "%previous").split("func.call")[0]
        mixed = call(
            "mix", "%key", "%value", "%scratch", "%site", "%band", "%kvhead", "%visible"
        )
        head = main.split("func.call")[0]
        send = synchronization("qk", 4, 5, sending=True)
        main = (
            "%has_previous = arith.cmpi sge, %band, %depth : i32\nscf.if %has_previous {\n"
            + indent(start + prior + mixed + head + send, "  ")
            + "} else {\n"
            + indent(main, "  ")
            + "}\n"
        )
    body += (
        "scf.for %band = %zero to %bands step %one : i32 {\n"
        + indent(main, "  ")
        + "}\n"
    )
    for k in range(DEPTH, 0, -1):
        name = f"%flush_{k}"
        body += f"{name} = arith.subi %bands, %depth_{k} : i32\n" + run_pv(cube, name)
    if cube:
        body += call("cube_end", "%old_ctrl")
    else:
        body += call(
            "output",
            "%output",
            "%flags",
            "%scratch",
            "%site",
            "%tile",
            "%head_pair",
            "%sub",
        )
    return (
        body
        + synchronization("release", 12, sending=not cube)
        + "hivm.hir.pipe_barrier[<PIPE_ALL>]\n"
    )


def entry_body(cube):
    text = "hivm.hir.set_ffts_base_addr %arg0\n%index = arith.constant 0 : index\n"
    params = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "depth": DEPTH,
        **{f"depth_{k}": k for k in range(1, DEPTH + 1)},
        "head_pairs_per_kv": 4,
        "sites": 24,
        "tile_tokens": 64,
        "last_tile": 127,
        "tasks_per_kv": 512,
        "band_keys": 512,
        "band_round": 511,
        "tasks": 1024,
        "query_tokens": 8192,
    }
    text += "".join(
        f"%{label} = arith.constant {value} : i32\n" for label, value in params.items()
    )
    text += "".join(
        f"%event_{event} = arith.constant {event} : i64\n" for event in range(1, 16)
    )
    text += "%raw_site = hivm.hir.get_block_idx -> i64\n%site = arith.trunci %raw_site : i64 to i32\n"
    if not cube:
        text += "%raw_sub = hivm.hir.get_sub_block_idx -> i64\n%sub = arith.trunci %raw_sub : i64 to i32\n"
    lengths = f"memref<1xi32, strided<[1], offset: ?>, {GM}>"
    text += (
        f"%lengths = memref.reinterpret_cast %arg9 to offset: [%index], sizes: [1], strides: [1]"
        f" : memref<?xi32, {GM}> to {lengths}\n"
        f"%context = memref.load %lengths[%index] : {lengths}\n"
        "%prefix = arith.subi %context, %query_tokens : i32\n"
    )
    args = (
        ("%query", "%key", "%value", "%phase", "%scratch")
        if cube
        else ("%qscale", "%vscale", "%scratch", "%phase", "%output", "%flags")
    )
    text += "".join(view(name) for name in args)
    return (
        text
        + "scf.for %task = %site to %tasks step %sites : i32 {\n"
        + indent(per_tile(cube), "  ")
        + "}\nreturn\n"
    )


def lower(raw):
    assert sha256(raw).hexdigest() == PIN
    lines = raw.decode().splitlines()
    (module,) = (line for line in lines if line.startswith("module attributes"))
    bodies = []
    for suffix in ("aic", "aiv"):
        (entry,) = (
            line
            for line in lines
            if line.startswith(f"  func.func @token_prefill_carried_mix_{suffix}(")
        )
        bodies.append(
            entry + "\n" + indent(entry_body(suffix == "aic"), "    ") + "  }"
        )
    return "\n".join((module, declarations(), *bodies, "}", ""))


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(lower(source.read_bytes()), encoding="utf-8")
