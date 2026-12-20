"""Second scheduling screen within the protected-page kernel.

All changes start from the same three-factor anchor. Only the build copy is
edited. No new approximation, calibration, guard or probability table is
allowed. A trial must survive the bitwise checks before being timed in vLLM.
"""

from hashlib import sha256
from pathlib import Path

import vector_interactions

# Byte offsets, not element offsets. Each case has one local change relative
# to fast3, except the explicitly named simultaneous changes.
CASES = {
    "peak_cross": ("cross",),
    "peak_stride": ("stride",),
    "peak_fold": ("fold",),
    "den_fold": ("den",),
    "pack_early": ("pack",),
    "rows8": ("rows8",),
    "bc32": ("bc32",),
    "bc128": ("bc128",),
    "bc256": ("bc256",),
    "bc384": ("bc384",),
    "co64": ("co64",),
    "co128": ("co128",),
    "co64_bc128": ("co64", "bc128"),
    "a64": ("a64",),
    "a128": ("a128",),
    "a192": ("a192",),
    "b32": ("b32",),
    "b128": ("b128",),
    "b192": ("b192",),
    "b224": ("b224",),
}


def register():
    cases = vector_interactions.register()
    anchor = cases["fast3"]
    for name in CASES:
        assert cases.setdefault(name, anchor) == anchor
    return cases


def definitions(names):
    controls = {k: list(CASES[k]) for k in names if k in CASES}
    if not controls:
        return None
    return {
        "anchor": "fast3",
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "edits": controls,
    }


def verify(cfg):
    register()
    vector_interactions.verify(cfg)
    assert cfg.get("lane_sweep") == definitions(cfg["vector_study"])


def edit(text, edits):
    """Keep live ranges of the offset broadcast and score temporary disjoint."""

    def subst(old, new, count=1):
        nonlocal text
        assert text.count(old) == count, old
        text = text.replace(old, new)

    assert "#define PV_OFFSET 1" in text and "constexpr int rows = 16;" in text
    assert "Partial = PvHalf + 32768 + 256;" in text
    assert "((band * 5) & 15)" in text
    assert len(set(edits).intersection({"stride", "cross", "fold"})) <= 1
    assert not ("pack" in edits and "den" in edits)

    def shift(prefix, allowed, default):
        found = [v for v in allowed if f"{prefix}{v}" in edits]
        assert len(found) <= 1
        return found[0] if found else default

    bc = shift("bc", (32, 128, 256, 384), 0)
    co = shift("co", (64, 128), 0)
    a = shift("a", (64, 128, 192), 0)
    b = shift("b", (32, 128, 192, 224), 256)
    # The expanded offset is dead before rs or m32 is produced. The
    # exponent factor is already live and must remain untouched.
    assert 256 + bc + 2048 <= 2496 + 256 and 2048 - co >= 1792 + 128
    assert 0 <= a <= b <= 256 and not (a % 32 or b % 32)
    if bc:
        subst("auto *bc = tmp + 128;", f"auto *bc = tmp + {128 + bc // 2};")
    if co:
        # Do not move ValueScale. The 2048-byte query scale buffer is
        # dead here, except for the last live scalar vector [1792,1920).
        subst(
            "scratch<__fp16>(Coefficients)", f"scratch<__fp16>(Coefficients - {co})", 2
        )
    if a or b != 256:
        subst("auto *b = a + 8192 + 128;", f"auto *b = a + 8192 + {(b - a) // 2};", 2)
        if a:
            subst(
                "auto *a = scratch<__fp16>(PvHalf);",
                f"auto *a = scratch<__fp16>(PvHalf + {a});",
                3,
            )
    if "rows8" in edits:
        subst("constexpr int rows = 16;", "constexpr int rows = 8;")
        subst(
            "for (int i = 0; i < 16; ++i) {\n            const int j",
            "for (int i = 0; i < 32; ++i) {\n            const int j",
        )
    if "cross" in edits:
        subst("vmax(a, x, x + 128,", "vmax(a, x, x + 256,")
        subst("vmax(b, x + 256, x + 384,", "vmax(b, x + 128, x + 384,")
    if "stride" in edits or "fold" in edits:
        # Store two consecutive groups in the same 256-half row. The
        # second pass keeps the left half at its original source address.
        start = text.index("        vmax(a, x, x + 128,")
        end = text.index("#endif", start)
        first = (
            "        vmax(a, x, x + 16, 128, 1, 2, 2, 8, 16, 16);\n"
            if "stride" in edits
            else "        vmax(a, x, x + 128, 64, 1, 1, 1, 16, 32, 32);\n"
            "        vmax(a + 128, x + 256, x + 384, 64, 1, 1, 1, 16, 32, 32);\n"
        )
        text = (
            text[:start]
            + first
            + """        pipe_barrier(PIPE_V);
        vmax(a, a, a + 128, 64, 1, 1, 1, 16, 16, 16);
        pipe_barrier(PIPE_V);
        vcmax(mx, a, 64, 1, 1, 16, Order_t::ONLY_VALUE);
"""
            + text[end:]
        )
    if "den" in edits:
        # Preserve the pairing and order of all FP16 additions.
        subst(
            "vadd(a, x, x + 128, 64, 1, 1, 1, 8, 32, 32);",
            "vadd(a, x, x + 128, 64, 1, 1, 1, 16, 32, 32);",
        )
        subst(
            "vadd(b, x + 256, x + 384, 64, 1, 1, 1, 8, 32, 32);",
            "vadd(a + 128, x + 256, x + 384, 64, 1, 1, 1, 16, 32, 32);",
        )
        subst(
            "vadd(a, a, b, 64, 1, 1, 1, 8, 8, 8);",
            "vadd(a, a, a + 128, 64, 1, 1, 1, 16, 16, 16);",
        )
        subst(
            "vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);",
            "vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 16, 16);",
        )
        subst("vcadd(rs, a, 64, 1, 1, 8, 0);", "vcadd(rs, a, 64, 1, 1, 16, 0);", 2)
    if "pack" in edits:
        # codes[16384:] aliases only b, which is dead at this point. Do
        # not issue the first half until vcadd has consumed all of a.
        assert a == 0
        code = "        vconv_f162s8f(codes + 16384, x + 16384, 128, 1, 1, 4, 8);\n"
        subst(code, "")
        before = "        vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);"
        subst(before, "        if (!edge)\n    " + code + before)
    return text


def specialize(path, name):
    if name in CASES:
        path.write_text(edit(path.read_text(), CASES[name]))
