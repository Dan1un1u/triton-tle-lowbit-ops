"""Optional Vector scheduling screen. Only private build inputs are touched."""

from hashlib import sha256
from pathlib import Path

# Avoid changing the order of the denominator sum or the P rounding sequence.
# These candidates can only be timed against the original orbit executable.
CASES = {
    "quarter": ("quarter",),
    "groupmax": ("groupmax",),
    "offset": ("offset",),
    "rows16": ("rows16",),
    "shift": ("shift",),
    "combined": ("quarter", "offset", "rows16", "shift"),
}


def signature():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# Max of four contiguous runs, with one short max tree across the four
# results. bc only holds the intercept after the last read of these maxima.
# The prior MTE3 write still owns PvHalf. Wait before that buffer is reused
# in the denominator, not before the max (which no longer touches PvHalf).
QUARTER = """    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            vcmax(bc + i * 64, x + i * 128, 64, 1, 1, 32, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        vmax(bc, bc, bc + 128, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xffffffffffffffffULL);
        vmax(mx, bc, bc + 64, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
"""


def specialize(path, variant):
    switches = CASES[variant]
    text = path.read_text()
    assert "orbit Vector probe" not in text
    assert "((band * 5) & 15)" in text
    if "quarter" in switches:
        start = text.index("    {\n        static_assert(PvHalf + 32768")
        end = text.index("    tick(4);", start)
        assert "#if PV_BLOCK_MAX" in text[start:end]
        text = text[:start] + QUARTER + text[end:]
        assert text.count("    tick(7);") == 1
        text = text.replace(
            "    tick(7);",
            """    tick(7);
    if (band > 0)
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);""",
        )
    if "groupmax" in switches:
        text = "#define PV_BLOCK_MAX 1\n" + text
    if "offset" in switches:
        text = "#define PV_OFFSET 1\n" + text
    if "rows16" in switches:
        start = text.index("        constexpr int rows = PV_ADVANCE ? 32 : 64;")
        end = text.index("            vmadd(", start)
        text = (
            text[:start]
            + """        constexpr int rows = 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j = (i & 3) * 128 + (i >> 2) * rows * 512;
            const int c = (i >> 2) * rows * 16;
"""
            + text[end:]
        )
    if "shift" in switches:
        # Shift the second temporary and the following MTE2 buffer by one
        # 256-byte vector. With this shift the last byte is exactly 192 KiB-1.
        old = "auto *b = a + 8192;"
        assert text.count(old) == (1 if "quarter" in switches else 2)
        text = text.replace(old, "auto *b = a + 8192 + 128;")
        old = "constexpr int Partial = PvHalf + 32768;"
        assert text.count(old) == 1
        text = text.replace(old, "constexpr int Partial = PvHalf + 32768 + 256;")
    path.write_text("// orbit Vector probe\n" + text)


def proof(inputs, key, ctx):
    """Require same controls, graph inputs, repeatability, flags and output bits."""
    import audit
    import phase_pages

    record = inputs[key]
    cfg = record["config"]
    verified = inputs[f"orbit_{ctx}"]
    base = verified["config"]
    assert record["completed"] and cfg["standalone_context"] == ctx
    assert cfg["vector_probe"] == signature() and cfg["guard_test"]
    assert cfg["advance_tiles"] and cfg["thresholds"] == "orbit"
    assert cfg["vector_study"] and set(cfg["vector_study"]) <= set(CASES)
    assert not cfg.get("phase_controls")
    phase_pages.validate(cfg)
    for flag in (
        "board",
        "center_sha256",
        "threshold_sha256",
        "threshold_source",
        "page_source",
        "wide",
        "overlap",
        "private",
        "ready",
        "vendor",
    ):
        assert cfg[flag] == base[flag]
    assert cfg["names"] == ["pv8", "inner16", "prior8", "prior16"] + cfg["vector_study"]
    assert len(cfg["names"]) == len(set(cfg["names"]))
    for name in ("f16" if ctx == 16384 else "s8", *cfg["names"][:4]):
        assert record["sha256"][name] == verified["sha256"][name]
    assert set(record["ranks"]) == {"0", "1"}
    out = {
        "binaries": record["sha256"],
        "variants": cfg["vector_study"],
        "rounds": cfg["rounds"],
    }
    for rank, run in record["ranks"].items():
        assert run["sha256"] == verified["ranks"][rank]["sha256"]
        out[rank] = {}
        assert run["stats"]["pv8"]["repeat"]
        for name in cfg["vector_study"]:
            row = run["stats"][name]
            assert row["same_orbit"] and row["repeat"] and row["l2"] < 0.01
            for case in ("normal", "boundary", "stress"):
                hit = run[case][name]
                assert hit["same_orbit"] and hit["rejection_exact"]
                assert hit["error"]["l2"] < 0.01 and hit["flag_diff"] == 0
                assert hit["rejects"] == run[case]["pv8"]["rejects"]
            item = out[rank][name] = {}
            for boundary in ("ready", "times"):
                current = run[boundary]["pv8"]
                new = run[boundary][name]
                assert len(new) == len(current) == cfg["rounds"]
                item[boundary] = audit.latency(current, new)
    return out
