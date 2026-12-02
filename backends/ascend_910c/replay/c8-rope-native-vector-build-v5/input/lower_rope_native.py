"""Replace two store calls in the validated, statically allocated vendor RoPE IR."""

import argparse
from hashlib import sha256
from math import prod
from pathlib import Path
import re


NAME = "split_qkv_rmsnorm_rope_kernel"
HEAD = f"  func.func @{NAME}("
LOOP = "    scf.for %arg15 = %c0_i32 to %12 step %c1_i32"
LOOP_END = "\n    }\n    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]"
STORE = "      func.call @store_ubuf_to_gm_1d_bfloat16_t"
Q_STORE = f"{STORE}(%cast_194, %cast_195, %c0_i32)"
K_STORE = f"{STORE}(%cast_274, %cast_275, %c0_i32)"
MEM_TYPES = {"i8": 1, "i32": 4, "i64": 8, "bf16": 2, "f16": 2, "f32": 4}
TEMPORARIES = ((28960, 56608), (70432, 95008))
COEFFICIENTS = ((190464, 192000),)
ROOT = re.compile(
    r"(%\w+) = hivm\.hir\.pointer_cast\(%c(\d+)_i64\) : "
    r"memref<(\d+(?:x\d+)*)x([a-z]+\d+), #hivm.address_space<ub>>"
)
ALIAS = re.compile(r"(%\w+) = memref\.(?:cast|collapse_shape|expand_shape|subview) (%\w+)")


def checked_replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    return text.replace(old, new, 1)


def overlaps(start, length, intervals):
    return any(start < upper and lower < start + length for lower, upper in intervals)


def roots(text):
    for m in ROOT.finditer(text):
        name, offset, shape, element = m.groups()
        size = prod(int(dim) for dim in shape.split("x")) * MEM_TYPES[element]
        if size:
            yield name, int(offset), size, m.start()


def verify_scratch(text):
    begin, end = text.index(LOOP), text.index(LOOP_END)
    query, key = text.index(Q_STORE), text.index(K_STORE)
    assert begin < query < key < end
    assert "<EVENT_ID6>" not in text
    assert "%78 = hivm.hir.pointer_cast(%c15136_i64) : memref<3x16x128xbf16" in text
    assert "%100 = hivm.hir.pointer_cast(%c27424_i64) : memref<3x2x128xbf16" in text
    assert all(not overlaps(off, size, COEFFICIENTS) for _, off, size, _ in roots(text))
    q_out_live = ((15136, 27424), *TEMPORARIES)
    assert all(not overlaps(off, size, q_out_live) for _, off, size, _ in roots(text[query:key]))
    for store in (Q_STORE, K_STORE):
        boundary = text.index(store)
        subsequent_uses = set(re.findall(r"%\w+", text[boundary:end]))
        for root, address, size, declaration in roots(text[:boundary]):
            if not overlaps(address, size, TEMPORARIES):
                continue
            assert declaration >= begin, (root, address, "persists across QK tiles")
            aliases = {root}
            for member, parent in ALIAS.findall(text[declaration:boundary]):
                if parent in aliases:
                    aliases.add(member)
            assert aliases.isdisjoint(subsequent_uses), (root, address, aliases & subsequent_uses)


def fmt_call(name, args, indent="      "):
    values = ", ".join(value for value, _ in args)
    types = ", ".join(kind for _, kind in args)
    return f"{indent}func.call @{name}({values}) : ({types}) -> ()"


def declare(name, args):
    types = ", ".join(kind for _, kind in args)
    attrs = "{hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}"
    return f"  func.func private @{name}({types}) attributes {attrs}\n"


def lower(text, mode):
    verify_scratch(text)
    extra = ("%out_bf16_q", "%out_bf16_k", "%out_int8", "%out_scale", "%out_fast_scale",
             "%key_scale", "%slots", "%c8_key")
    signature = "".join(f", {arg}: i64" for arg in extra)
    signature += ", %bf16_prefix: i32, %slot_capacity: i32"
    text = checked_replace(text, ", %arg12: i32", signature + ", %arg12: i32")
    before = "dense<[false, true, true, true, true, true, true, true, true, false, true, true, false, false, false]> : vector<15xi1>"
    flag_list = ["false", *(["true"] * 8), "false", "true", "true", *(["false"] * 13)]
    text = checked_replace(text, before, f"dense<[{', '.join(flag_list)}]> : vector<25xi1>")
    q_args = [(arg, "i64") for arg in ("%out_bf16_q", "%out_int8", "%out_scale", "%out_fast_scale")]
    q_args += [(arg, "i32") for arg in ("%native_first", "%native_valid", "%bf16_prefix")]
    k_args = [(arg, "i64") for arg in ("%out_bf16_k", "%slots", "%c8_key")]
    k_args += [(arg, "i32") for arg in ("%native_first", "%native_valid", "%bf16_prefix", "%slot_capacity")]
    scale_args = [("%key_scale", "i64")]

    decl = declare("flagos_rope_native_load_scale", scale_args)
    decl += declare("flagos_rope_native_query", q_args)
    if mode == "qk":
        decl += declare("flagos_rope_native_key", k_args)
    text = checked_replace(text, HEAD, decl + f"  func.func @flagos_norm_rope_{mode}_native(")
    prologue = fmt_call("flagos_rope_native_load_scale", scale_args, "    ")
    text = checked_replace(text, LOOP, prologue + "\n" + LOOP)
    q_line, = (line for line in text.splitlines() if line.startswith(Q_STORE))
    q_metadata = ("      %native_begin = arith.addi %18, %35 : index\n"
                  "      %native_first = arith.index_cast %native_begin : index to i32\n"
                  "      %native_valid = arith.index_cast %44 : index to i32\n")
    text = checked_replace(text, q_line, q_metadata + fmt_call("flagos_rope_native_query", q_args))
    k_line, = (line for line in text.splitlines() if line.startswith(K_STORE))
    if mode == "qk":
        text = checked_replace(text, k_line, fmt_call("flagos_rope_native_key", k_args))
    else:
        wait = "      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID6>]\n"
        text = checked_replace(text, k_line, wait + k_line)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("q", "qk"))
    parser.add_argument("source", type=Path)
    parser.add_argument("expected_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == args.expected_sha256
    args.output.write_text(lower(raw.decode(), args.mode), encoding="utf-8")
