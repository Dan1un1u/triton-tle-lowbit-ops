"""Carry Cube's 128-key stripes through the Vector and, optionally, back to PV.

No global transpose kernel. Q, K, V, the page table, work allocation,
write sizes, causal geometry and the external ABI are unchanged. The
four physical stripes still see the same elementwise phase table.
"""

from pathlib import Path

# tuple: change the GM score layout, change the GM P layout, split DMAs.
PLANS = {
    "ubstripe": (False, False, False),
    "qstripe": (True, False, False),
    "pstripe": (False, True, False),
    "stripe": (True, True, False),
    "burst4": (True, True, True),
}


def validate(tag, ctx):
    if tag is not None and ctx == 16384 and not PLANS[tag][0]:
        # The special FP16-score path overlaps two 32 KiB halves. Do not
        # attempt an in-place permutation of the current half.
        raise ValueError("Wide scores require a striped Fixpipe destination")


def _replace(src, old, new, count=1):
    assert src.count(old) == count, old
    return src.replace(old, new)


def _dma(load, packed, split):
    # The 128 rows of a Cube result are shared by two 64-row Vector cores.
    # GM: [4,2,64,128]. UB: [4,64,128]. All strides are in 32-byte blocks.
    n = 256 if packed else 512
    func = "copy_gm_to_ubuf" if load else "copy_ubuf_to_gm"
    ub = "scratch<int8_t>(InputU8)" if load else "codes" if packed else "x"
    gm = "storage" if load else "destination" if packed else "dst"
    if split:
        gm += " + i * 16384 + sub * 8192"
        ub += " + i * 8192"
        return f"""#pragma unroll
        for (int i = 0; i < 4; ++i)
            {func}({ub if load else gm}, {gm if load else ub}, 0, 1, {n}, 0, 0);"""
    gm += " + sub * 8192"
    gap = f"{n}, 0" if load else f"0, {n}"
    return f"{func}({ub if load else gm}, {gm if load else ub}, 0, 4, {n}, {gap});"


def _scores(text, striped, split):
    if not striped:
        # In the narrow path the widening move from signed byte to half
        # already reads all keys exactly once. Use it to change UB order.
        return _replace(
            text,
            """    vconv_s82f16(x, codes, 128, 1, 1, 8, 4);
    vconv_s82f16(x + 16384, codes + 16384, 128, 1, 1, 8, 4);""",
            """#pragma unroll
    for (int i = 0; i < 4; ++i)
        vconv_s82f16(x + i * 8192, codes + i * 128, 64, 1, 1, 8, 16);""",
        )
    a = text.index("    copy_gm_to_ubuf(scratch<int8_t>(InputU8) + 0 * Elements")
    b = text.index("#endif", a)
    assert text[a:b].count("copy_gm_to_ubuf") == 4
    text = text[:a] + "    " + _dma(True, True, split) + "\n" + text[b:]
    text = _replace(
        text,
        "reinterpret_cast<__gm__ __fp16 *>(storage) + sub * VectorRows * Keys",
        "reinterpret_cast<__gm__ __fp16 *>(storage) + sub * 8192",
        2,
    )
    text = _replace(
        text,
        "src + (upper ? 16384 : 0),\n                    0, 1, 1024, 0, 0);",
        "src + (upper ? 32768 : 0),\n                    0, 2, 512, 512, 0);",
    )
    text = _replace(
        text,
        "src + (upper ? 0 : 16384), 0, 1, 1024, 0, 0);",
        "src + (upper ? 0 : 32768), 0, 2, 512, 512, 0);",
    )
    return _replace(
        text, "0, 1, VectorRows * Keys * 2 / BlockBytes, 0, 0);", "0, 4, 512, 512, 0);"
    )


def _weights(text, striped, split):
    original = "copy_ubuf_to_gm(dst + first_row * Keys, x, 0, 1, 2048, 0, 0);"
    if striped:
        text = _replace(text, original, _dma(False, False, split))
        return _replace(
            text,
            "copy_ubuf_to_gm(destination + first_row * Keys, codes, 0, 1, 1024, 0, 0);",
            _dma(False, True, split),
        )
    text = _replace(
        text,
        original,
        """#pragma unroll
        for (int i = 0; i < 4; ++i)
            copy_ubuf_to_gm(dst + first_row * Keys + i * 128, x + i * 8192, 0, 64, 8, 0, 24);""",
    )
    return _replace(
        text,
        """        vconv_f162s8f(codes, x, 128, 1, 1, 4, 8);
        vconv_f162s8f(codes + 16384, x + 16384, 128, 1, 1, 4, 8);""",
        """#pragma unroll
        for (int i = 0; i < 4; ++i)
            vconv_f162s8f(codes + i * 128, x + i * 8192, 64, 1, 1, 16, 8);""",
    )


def vector(text, tag):
    assert "((band * 5) & 15)" in text and "#define PV_OFFSET 1" in text
    scores, weights, split = PLANS[tag]
    text = _scores(text, scores, split)
    text = _weights(text, weights, split)
    # Each head pair reuses the same causal row of the unstriped mask.
    text = _replace(
        text,
        "vmin(x + i * 128, x + i * 128, mask + (i % 4) * 128, 32, 1, 1, 1, 64, 64, 32);",
        """auto *h = x + (i % 4) * 8192 + (i / 4) * 128;
            vmin(h, h, mask + (i % 4) * 128, 32, 1, 1, 1, 16, 16, 32);""",
    )
    text = _replace(text, "x + i * 128, x + i * 128,", "x + i * 8192, x + i * 8192,", 3)
    text = _replace(text, "64, 1, 1, 0, 32, 32, 1);", "64, 1, 1, 0, 8, 8, 1);", 3)
    text = _replace(
        text,
        "x, x + 128, 64, 1, 1, 1, 8, 32, 32);",
        "x, x + 8192, 64, 1, 1, 1, 8, 8, 8);",
        2,
    )
    text = _replace(
        text,
        "x + 256, x + 384, 64, 1, 1, 1, 8, 32, 32);",
        "x + 16384, x + 24576, 64, 1, 1, 1, 8, 8, 8);",
        2,
    )
    text = _replace(
        text,
        "(i & 3) * 128 + (i >> 2) * rows * 512;",
        "(i & 3) * 8192 + (i >> 2) * rows * 128;",
    )
    text = _replace(
        text,
        "vmadd(x + j, coeff + c, bc + c, rows, 1, 0, 0, 32, 1, 1);",
        "vmadd(x + j, coeff + c, bc + c, rows, 1, 0, 0, 8, 1, 1);",
    )
    guard = """
    static_assert(VectorRows == 64 && Keys == 512 && Elements == 8192);
    static_assert(paged::TileRows == 128 && paged::PageKeys == 128);
    static_assert(PV_BLOCK_MAX == 0 && PV_BLOCK_SUM == 0 && PV_PAIR_DEN == 0);
"""
    if not scores:
        guard += "\n#ifdef PV8_WIDE_QK\n#error wide scores need striped GM\n#endif\n"
    return _replace(
        text,
        "    auto *codes = scratch<int8_t>(InputU8)",
        guard + "    auto *codes = scratch<int8_t>(InputU8)",
    )


def apply(root: Path, tag):
    if not tag:
        return
    scores, weights, _ = PLANS[tag]
    src = root / "c8_paged_int8_pv_vector.cce"
    src.write_text(vector(src.read_text(), tag))
    cube = root / "c8_paged_int8_pv_cube.cce"
    inner = root / "c8_inner_float_control.cce"
    product = root / "c8_band_pv_cube.cce"
    t, u = cube.read_text(), inner.read_text()
    if scores:
        t = _replace(
            t,
            "qk_page(score + page * PageKeys,",
            "qk_page(score + page * PageKeys * TileRows,",
        )
        t = _replace(
            t,
            "PageKeys, TileRows, BandKeys, TileRows,",
            "PageKeys, TileRows, PageKeys, TileRows,",
        )
        a = "score + i * 128, z, 0, 128, 128, LD, 128,"
        b = "score + i * Stripe, z, 0, 128, 128, 128, 128,"
        t, u = _replace(t, a, b), _replace(u, a, b)
    if weights:
        t = _replace(t, "pl1, p + i*128,", "pl1, p + i*16384,", 2)
        t = _replace(t, "16*512, 512, 16, 1, 2048);", "16*128, 128, 16, 1, 2048);", 2)
        t = _replace(
            t,
            "int8_product<true, BandKeys>(probability + step * kKeys,",
            "int8_product<true, PageKeys>(probability + step * kKeys * TileRows,",
        )
        for prefix in ("p", "prob"):
            a = f"{prefix} + i * 128, 0, 8, 16, 128, 16 * LD, LD,"
            b = f"{prefix} + i * Stripe, 0, 8, 16, 128, 16 * 128, 128,"
            if prefix == "p":
                t = _replace(t, a, b)
            else:
                u = _replace(u, a, b)
        product.write_text(
            _replace(
                product.read_text(),
                "16 * 512, 512, 16, 1, 2048);",
                "16 * 128, 128, 16, 1, 2048);",
            )
        )
    cube.write_text(t)
    inner.write_text(u)
