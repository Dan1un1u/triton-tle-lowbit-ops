"""Combine the common mass check and output write, with a separate rejected path."""
from hashlib import sha256
from pathlib import Path
import sys


ENTRY_SHA = "a84d5f64c5243a0e8975ac908eb165ffad0011b484164ba4c4b53ceac07230f4"
GUARD_SHA = "486147f74dd14d2b469c12704d36cb5305c9bb830eaf7dde3b3c88ee9b553eb2"


def verified(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path
    return raw.decode()


def replace(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def prepare_guard(source):
    source = replace(source, "def check_causal_mass(", "def check_mass_output(")
    marker = "    MASS_MIN: tl.constexpr, MASS_MAX: tl.constexpr, V_SCALE_LIMIT: tl.constexpr,\n"
    source = replace(source, marker, marker + "    numerator, output, WRITE_TOKENS: tl.constexpr,\n")
    start = source.index("    length = tl.minimum(")
    end = source.index("    flags = ", start)
    source = source[:start] + """    value_scale = tl.load(value_head_scales + kv_head)
    usable_scale = (value_scale > 0.0) & (value_scale <= V_SCALE_LIMIT)
    den = tl.load(den_out + task * 128 + tl.arange(0, 128)).reshape((2, 64))
    usable_mass = (den >= MASS_MIN) & (den <= MASS_MAX)
    accepted = tl.min(usable_mass.to(tl.int32), axis=1) != 0
    if (tl.min(accepted.to(tl.int32), axis=0) == 0) & usable_scale:
        length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
        base = length - count
        pages = tl.where((q0 + 64 <= count) & (base >= 0), tl.cdiv(base + q0 + 64, 128), 0)
        index = tl.arange(0, TABLE_WIDTH)
        page = tl.load(table + batch * TABLE_STRIDE + index,
                       (index < TABLE_PAGES) & (index < pages), other=-1)
        has_key = tl.sum(((page >= 0) & (page < PHYSICAL)).to(tl.int32), axis=0) != 0
        accepted = accepted | ~has_key
""" + source[end:]
    return source + """    elif WRITE_TOKENS > 0:
        if q0 < count:
            d = tl.arange(0, 256)
            heads2 = tl.arange(0, 2)
            first_head = (group % groups) * 2
            for start in range(64 // WRITE_TOKENS):
                token = start * WRITE_TOKENS + tl.arange(0, WRITE_TOKENS)
                rows = task * 128 + token[:, None] * 2 + heads2[None, :]
                denom = tl.load(den_out + rows)
                inv = 1.0 / tl.where(denom > 0.0, denom, 1.0)
                inv *= value_scale
                src = (task * 128 + token * 2) * 128
                values = tl.load(numerator + src[:, None] + d[None, :]).reshape((WRITE_TOKENS, 2, 128))
                answer = (values * inv[:, :, None]).reshape((WRITE_TOKENS, 256))
                dst = ((first + q0 + token) * HEADS + first_head) * 128
                tl.store(output + dst[:, None] + d[None, :], answer, (q0 + token < count)[:, None])
"""


def write_fallback(grouped):
    grouped = replace(grouped, "def token_prefill_grouped(\n    enabled,",
                      "def token_prefill_grouped_output(\n    enabled, output, value_head_scales,")
    for rows, acc, den, indent in (("rows", "accum", "den", " " * 24),
                                  ("upper", "accum_upper", "den_upper", " " * 28)):
        old = (f"{indent}tl.store(den_out + task * 128 + {rows}, {den})\n"
               f"{indent}tl.store(num_out + task * 16384 + {rows}[:, None] * 128 + col[None, :], {acc})")
        target = (
            f"{indent}value_scale = tl.load(value_head_scales + kv_head)\n"
            f"{indent}inv = 1.0 / tl.where({den} > 0.0, {den}, 1.0)\n"
            f"{indent}inv *= value_scale\n"
            f"{indent}dst = _query_address({rows}, unused_first, q0, group, HEADS)\n"
            f"{indent}tl.store(output + dst[:, None] * 128 + col[None, :], {acc} * inv[:, None],\n"
            f"{indent}         (q0 + {rows} // 2 < count)[:, None])"
        )
        grouped = replace(grouped, old, target)
    return grouped


def prepare_entry(source):
    source = replace(source, "from .attention_ascend import _query_tile,", "from .attention_ascend import _query_address, _query_tile,")
    source = replace(source, "grouped_fallback=False, fused_kv=False):",
                     "grouped_fallback=False, fused_kv=False, normalize_tokens=0):")
    prefix = '@triton.jit(do_not_specialize=["first_tile"])\ndef token_prefill_grouped('
    start = source.index(prefix)
    end = source.index("\ndef npu_paired_paged_prefill", start)
    source = source[:end] + write_fallback(source[start:end]) + source[end:]
    h0 = source.index("            check_prefix_mass[grid](\n")
    h1 = source.index("        if grouped_fallback:", h0)
    guard_call = source[h0:h1]
    guard_call = replace(guard_call, "            check_prefix_mass[grid](\n", "            guard_args = (\n")
    guard_call = replace(guard_call, "                num_warps=4, multibuffer=False,\n", "")
    source = source[:h0] + guard_call + """            output_args = (numerator, output, normalize_tokens) if normalize_tokens else ()
            check_prefix_mass[grid](*guard_args, *output_args, num_warps=4, multibuffer=False)
""" + source[h1:]
    source = replace(source, "            token_prefill_grouped[(workers,)](\n                enabled, query,",
                     """            tail_kernel = token_prefill_grouped_output if normalize_tokens > 0 else token_prefill_grouped
            output_args = (output, value_head_scales) if normalize_tokens > 0 else ()
            tail_kernel[(workers,)](
                enabled, *output_args, query,""")
    f0, f1 = source.index("    finish_contiguous[("), source.index("    return output\n")
    source = source[:f0] + "    if normalize_tokens <= 0:\n" + \
        "".join("    " + row for row in source[f0:f1].splitlines(keepends=True)) + source[f1:]
    return source


if __name__ == "__main__":
    entry, guard, output = map(Path, sys.argv[1:])
    (output / "attention_normalized.py").write_bytes(prepare_entry(verified(entry, ENTRY_SHA)).encode())
    (output / "guard_normalized.py").write_bytes(prepare_guard(verified(guard, GUARD_SHA)).encode())
