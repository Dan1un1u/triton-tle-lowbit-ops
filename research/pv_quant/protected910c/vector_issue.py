"""Bit-exact issue groups for the wide and narrow PV kernels.

Keep the four existing generators immutable so the archived controls and
their manifests continue to verify. No conversion of the per-page exp(max)
or the running numerator to a narrower type is allowed.
"""

from hashlib import sha256
from pathlib import Path

import tile_order

# Experiments are relative to fast3. Only use narrow-only changes in the
# 24K/32K build. These placements are invalid with overlapping wide scores.
COMMON = (
    "merge32",
    "merge16",
    "mergeflip",
    "mergecols",
    "movepart",
    "edgewait",
    "colexp",
    "colaffine",
    "denfirst",
    "densplit",
    "denpipe",
    "phase64",
    "phase32",
    "exp64",
    "exp32",
    "pack64",
    "pack32",
    "packcols",
)
NARROW = ("flatload", "merge64b", "merge128b", "merge256b")
CASES = {k: (k,) for k in (*COMMON, *NARROW)}


def register():
    cases = tile_order.register()
    for k in CASES:
        assert cases.setdefault(k, cases["fast3"]) == cases["fast3"]
    return cases


def definitions(cfg):
    picked = {k: list(CASES[k]) for k in cfg["vector_study"] if k in CASES}
    if not picked:
        return None
    if cfg["standalone_context"] == 16384 and set(picked).intersection(NARROW):
        raise ValueError("Narrow score buffer edits cannot use the wide overlap layout")
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "anchor": "fast3",
        "switches": picked,
    }


def verify(cfg):
    register()
    tile_order.verify(cfg)
    assert cfg.get("vector_issue") == definitions(cfg)


def replace_one(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def split_lines(text, src, count, step):
    # The two original instructions cover the same 32768 elements as the
    # new groups. Both source and destination stay 32-byte aligned.
    original = "".join(src(offset, 128) for offset in (0, 16384))
    return replace_one(
        text, original, "".join(src(off, count) for off in range(0, 32768, step))
    )


def add(base, off):
    return base if not off else f"{base} + {off}"


def edit(text, switches):
    assert "#define PV_OFFSET 1" in text
    assert "auto *codes = scratch<int8_t>(InputU8)" in text
    assert set(switches) <= CASES.keys()
    assert "((band * 5) & 15)" in text

    def select(*opts):
        chosen = [key for key in switches if key in opts]
        assert len(chosen) <= 1, chosen
        return chosen[0] if chosen else None

    if "flatload" in switches:
        start = text.index(
            "    copy_gm_to_ubuf(scratch<int8_t>(InputU8) + 0 * Elements"
        )
        end = text.index("#endif", start)
        assert text[start:end].count("copy_gm_to_ubuf") == 4
        assert "Elements / BlockBytes" in text[start:end]
        text = (
            text[:start]
            + """    static_assert(4 * Elements == 32768);
    copy_gm_to_ubuf(scratch<int8_t>(InputU8), storage + sub * VectorRows * Keys,
                    0, 1, 4 * Elements / BlockBytes, 0, 0);
"""
            + text[end:]
        )
    if "movepart" in switches:
        # Both copies use MTE2. Issue the independent partial before fetching
        # scores. Its buffer is released by the same V->MTE2 event as before.
        start = text.index("    // Merge the page produced three slots earlier.")
        end = text.index("#pragma unroll", start)
        block = text[start:end]
        assert "PIPE_V, PIPE_MTE2, EVENT_ID4" in block
        assert "PIPE_MTE2, PIPE_V, EVENT_ID4" in block
        text = text[:start] + text[end:]
        text = replace_one(text, "    tick(0);\n", "    tick(0);\n" + block)

    if "edgewait" in switches:
        # Do not drain unrelated V or MTE2 operations at the two boundaries.
        # As with PV_INNER_FLOAT, wait on the MTE3 protecting X before exit.
        start = text.index("#ifdef PV_INNER_FLOAT\n        // Allow denominator")
        end = text.index("#endif", start) + len("#endif")
        text = (
            text[:start]
            + "        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);"
            + text[end:]
        )
        old = "#ifdef PV_INNER_FLOAT\n    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);\n#endif"
        text = replace_one(
            text, old, "    if (edge)\n        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);"
        )

    off = select("merge64b", "merge128b", "merge256b")
    if off:
        # X16 is dead once the P block has been written. Narrow QK's next
        # score DMA owns only [0,32768). The cast needs exactly 32768 bytes.
        n = int(off[5:-1])
        assert 32768 + n + 32768 <= 98304 and n % 32 == 0
        text = replace_one(
            text, "constexpr int Merge = X16;", f"constexpr int Merge = X16 + {n};"
        )

    group = select("merge16", "merge32", "mergeflip", "mergecols")
    if group:
        # Each row has 128 FP32 channels. Both FP32 inputs to the vmla are
        # unchanged. A broadcast coefficient occupies one block of 8 floats.
        start = text.index("        vmla(acc, part32, pc,")
        end = text.index("        pipe_barrier", start)
        assert text[start:end].count("vmla(") == 2
        size = 16 if group == "merge16" else 32 if group == "merge32" else 64
        lines = []
        for row in range(0, 64, size):
            for half in (0, 64):
                a = add("acc", 128 * row + half)
                p = add("part32", 128 * row + half)
                c = add("pc", 8 * row)
                if group == "mergeflip":
                    lines.append(
                        f"        vmla({a}, {c}, {p}, {size}, 1, 0, 1, 16, 1, 16);\n"
                    )
                elif group == "mergecols":
                    # Stride two FP32 blocks within a row. Two independent
                    # issues consume the even and odd blocks, respectively.
                    lines.append(
                        f"        vmla({add('acc', half // 8)}, {add('part32', half // 8)}, pc, 64, 2, 2, 0, 16, 16, 1);\n"
                    )
                else:
                    lines.append(
                        f"        vmla({a}, {p}, {c}, {size}, 1, 1, 0, 16, 16, 1);\n"
                    )
        text = text[:start] + "".join(lines) + text[end:]

    group = select("colaffine", "colexp")
    if group == "colaffine":
        # Same 4x4 affine matrix of issues, exchange the loop indices.
        text = replace_one(
            text,
            "(i & 3) * 128 + (i >> 2) * rows * 512",
            "(i >> 2) * 128 + (i & 3) * rows * 512",
        )
        text = replace_one(
            text,
            "const int c = (i >> 2) * rows * 16;",
            "const int c = (i & 3) * rows * 16;",
        )

    def exponent(offset, count):
        ptr = add("x", offset)
        return f"    vexp({ptr}, {ptr}, {count}, 1, 1, 8, 8);\n"

    group = select("exp64", "exp32", "colexp")
    if group == "colexp":
        lines = [
            f"    vexp({add('x', i)}, {add('x', i)}, 64, 1, 1, 32, 32);\n"
            for i in range(0, 512, 128)
        ]
        text = replace_one(
            text, exponent(0, 128) + exponent(16384, 128), "".join(lines)
        )
    elif group:
        n = int(group[3:])
        text = split_lines(text, exponent, n, 128 * n)

    def pack(offset, count):
        return f"        vconv_f162s8f({add('codes', offset)}, {add('x', offset)}, {count}, 1, 1, 4, 8);\n"

    group = select("pack64", "pack32", "packcols")
    if group == "packcols":
        lines = [
            f"        vconv_f162s8f({add('codes', i)}, {add('x', i)}, 64, 1, 1, 16, 32);\n"
            for i in range(0, 512, 128)
        ]
        text = replace_one(text, pack(0, 128) + pack(16384, 128), "".join(lines))
    elif group:
        n = int(group[4:])
        text = split_lines(text, pack, n, 128 * n)

    # Touch only the default reduction, not PV_BLOCK_SUM. The order of
    # FP16 additions is unchanged and rs cannot overlap the active MX.
    start = text.index("        vadd(a, x, x + 128, 64,")
    end = text.index("    tick(10);", start)
    block = text[start:end]
    group = select("phase64", "phase32")
    if group:
        n = int(group[5:])

        def phase(offset, count):
            ptr = add("x", offset)
            return f"            vadd({ptr}, {ptr}, order, {count}, 1, 1, 1 - PV_BROADCAST, 8, 8, 0);\n"

        block = split_lines(block, phase, n, 128 * n)
    group = select("denfirst", "densplit", "denpipe")
    if group:
        assert "vadd(a, a, b, 64, 1, 1, 1, 8, 8, 8);" in block
        j = block.index("        tick(8);")
        k = block.index("        if (!edge) {", j)
        z = block.index("        }\n", k) + 10
        sub = block[k:z]
        assert sub.endswith("        }\n") and "vadd(x" in sub
        scale = "        vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);\n"
        reduce = "        vcadd(rs, a, 64, 1, 1, 8, 0);\n"
        fence = "        pipe_barrier(PIPE_V);\n"
        block = block[:k] + block[z:]
        if group == "denfirst":
            block = replace_one(block, scale + fence, scale + sub + fence)
        if group == "densplit":
            block = replace_one(block, reduce + fence, reduce + sub + fence)
        if group == "denpipe":
            ops = sub.splitlines(keepends=True)
            part = len(ops) // 2
            assert len(ops) % 2 == 0
            block = replace_one(
                block,
                scale + fence + reduce + fence,
                scale
                + "".join(ops[:part] + ops[-1:])
                + fence
                + reduce
                + "".join(ops[:1] + ops[part:])
                + fence,
            )
    return text[:start] + block + text[end:]


def specialize(path, name):
    if name in CASES:
        path.write_text(edit(path.read_text(), CASES[name]))
