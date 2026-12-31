"""C8 schedule transplants for the three-slot Orbit (K512) generator."""

from pathlib import Path

BASE = "r7+den+center+native+prefix"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def weave(c):
    # Move QK issue up to K-ready. Independent P/V loads can execute during QK.
    # Keep both FIX barriers and the original left-to-right PV order.
    start = c.index(
        "        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);",
        c.index("void fused_stripe("),
    )
    stop = c.index("        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);", start)
    block = c[start:stop]
    assert "mad(z, q0, k0," in block and "mad(acc" not in block
    where = c.index(
        "        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);",
        c.index("void fused_stripe("),
    )
    return c[:where] + block + c[where:start] + c[stop:]


def reuse(source, c):
    # Original 24-site grid. Cache one K512/V512 pair per KV head in the
    # upper 256 KiB of each Cube L1. No state shared across launches or layers.
    lower = source / "lower_c8_paged_int8_pv.py"
    text = lower.read_text()
    assert "scf.for %launch_id = %site to %tasks step %sites" in text
    text = once(
        text,
        '"mix", "%key", "%value", "%scratch", "%site",',
        '"mix", "%key", "%value", "%scratch", "%zw_core",',
    )
    text = once(
        text,
        "        mixed = call(",
        """        start += ("%zw_first = arith.cmpi slt, %launch_id, %sites : i32\\n"
                  "%zw_mark = arith.addi %site, %sites : i32\\n"
                  "%zw_core = arith.select %zw_first, %zw_mark, %site : i32\\n")
        mixed = call(""",
    )
    lower.write_text(text)
    c = once(
        c,
        "        const int prev = band - 3;",
        """        const bool seed = core >= 24;
        if (seed) core -= 24;
        const int prev = band - 3;""",
    )
    c = once(
        c,
        "bool init, bool last, __gm__ int8_t *bias)",
        "bool init, bool last, __gm__ int8_t *bias, int head)",
    )
    c = once(c, "i == 0, last, bias);", "i == 0, last, bias, kvhead);")
    for label, base in [("K", 262144), ("V", 393216)]:
        c = once(
            c,
            f"(Local{label} + i * Stripe)",
            f"((first ? {base} + head * 65536 : Local{label}) + i * Stripe)",
        )
        tok = f"        copy_gm_to_cbuf({label.lower()}t,"
        c = once(c, tok, "        if (!first)\n    " + tok)
    return once(
        c,
        "        bool first = band == 3 + PV_FIRST;",
        """        bool first = band == 3 + PV_FIRST;
        if (first && seed) {
#pragma unroll
            for (int h=0; h<2; ++h) {
#pragma unroll
                for (int t=0; t<4; ++t) {
                    const int off = h*65536 + t*Stripe;
                    const int src = (h-kvhead)*65536 + t*128*32;
                    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ int8_t *>(262144+off),
                                    reinterpret_cast<__gm__ uint64_t *>(k+src),0,4,128,384,0,(pad_t)0);
                    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ int8_t *>(393216+off),
                                    reinterpret_cast<__gm__ uint64_t *>(v+src),0,4,128,384,0,(pad_t)0);
                }
            }
        }""",
    )


def trim(x):
    # Only the final protected band is partial. Its consumer already reads
    # ceil(valid/128) stripes. Preserve the full softmax and denominator.
    return once(
        x,
        "        copy_ubuf_to_gm(dst + sub * 8192, x, 0, 4, 512, 0, 512);",
        """        const int active = paged::bounded_count(absolute_start + TileTokens - band * Keys, Keys);
        const int stripes = (active + 127) / 128;
        copy_ubuf_to_gm(dst + sub * 8192, x, 0, stripes, 512, 0, 512);""",
    )


FILES = (
    "c8_band_pv_cube.cce",
    "c8_inner_float_control.cce",
    "c8_paged_int8_pv_cube.cce",
    "c8_paged_int8_pv_layout.h",
    "c8_paged_int8_pv_vector.cce",
    "c8_stream_pv_pack.cce",
    "lower_c8_paged_int8_pv.py",
)


def candidate_files(folder):
    """Use the same list during local packaging and device-side overlay."""
    import re

    names = []
    for file in sorted(folder.iterdir()):
        if file.name == "__pycache__" and file.is_dir() and not file.is_symlink():
            continue
        if file.is_symlink() or not file.is_file() or (
            file.name not in FILES and not re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:h|hpp|cce)", file.name)
        ):
            raise ValueError(f"unsupported Orbit candidate file: {file.name}")
        names.append(file.name)
    missing = set(FILES) - set(names)
    if missing:
        raise FileNotFoundError(", ".join(sorted(missing)))
    return names


def copy_candidate(dst):
    import shutil

    folder = Path(__file__).parent / "candidate"
    names = candidate_files(folder)
    for name in names:
        target = dst / name
        if target.is_symlink() or (name not in FILES and target.exists()):
            raise FileExistsError(name)
        if name in FILES and not target.is_file():
            raise FileNotFoundError(name)
    for name in names:
        shutil.copyfile(folder / name, dst / name)


def install(folder):
    screen = Path(folder) / "screen.py"
    screen.write_text(
        once(
            screen.read_text(),
            'token in {"compact","writefirst"',
            'token in {"zwlag","zwboth","zwkv","zwtrim","zwall","zw68","stock68","workspace","compact","writefirst"',
        )
    )
    screen.write_text(
        once(
            screen.read_text(),
            "    variants.apply(src, name)",
            """
    if name.endswith("+workspace"):
        from zw_schedule import copy_candidate
        copy_candidate(src)
    else:
        variants.apply(src, name)""",
        )
    )
    # The input provenance stays pinned. Only the fresh replay is rebound.
    s = once(
        screen.read_text(), "import variants", "import variants\nimport orbit_board"
    )
    s = once(s, 'cfg["board"] == args.board', 'cfg["board"] == orbit_board.anchor()')
    s = once(
        s,
        'wide_data["config"]["board"]==args.board',
        'wide_data["config"]["board"]==orbit_board.anchor()',
    )
    screen.write_text(
        once(
            s,
            '    cfg["cost_probes"] = probes',
            """    orbit_board.bind(stage, cfg["board"], args.board, model=False)
    cfg["template_board"] = cfg["board"]
    cfg["board"] = args.board
    cfg["cost_probes"] = probes""",
        )
    )
    path = Path(folder) / "variants.py"
    old = '        elif key == "wide":'
    path.write_text(
        once(
            path.read_text(),
            old,
            """        elif key in ("zwlag","zwkv","zwboth","zwtrim","zwall","zw68","stock68"):
            import zw_schedule
            assert recipe.removeprefix("wide+") == zw_schedule.BASE + "+" + key
            assert "#define PV8_WIDE_QK 1" in h
            if key in ("zw68", "stock68"):
                import upper_mass
                x = upper_mass.patch(x)
                key = "zwall" if key=="zw68" else "stock"
            if key in ("zwkv","zwboth","zwall"):
                c = zw_schedule.reuse(source,c)
            if key in ("zwlag","zwboth","zwall"):
                c = zw_schedule.weave(c)
            if key in ("zwtrim","zwall"):
                assert "#define PV_ADVANCE 1" in h and "#define PV_EDGE_DMA 1" in h
                assert "if (i >= stripes) continue;" in c
                x = zw_schedule.trim(x)
"""
            + old,
        )
    )


if __name__ == "__main__":
    install(Path(__file__).parent)
