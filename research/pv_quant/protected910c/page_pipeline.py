"""A shorter joint QK/PV ring and exact prologue/drain experiments.

Do not change the GM allocation, control ABI, probability calculation or
order of additions. The Advancing 3-slot implementation is the control.
Edits apply only to a private copy of the mixed-PV build input.
"""

from hashlib import sha256
from pathlib import Path

import vector_issue

CASES = {
    "ring2": ("two",),
    "qonce": ("keepq",),
    "drainv": ("v",),
    "drainc": ("c",),
    "drain": ("v", "c"),
    "pipe3": ("keepq", "v", "c"),
    "pipe2": ("two", "keepq", "v", "c"),
}
VECTOR = "c8_paged_int8_pv_vector.cce"
CUBE = "c8_paged_int8_pv_cube.cce"
LOWER = "lower_c8_paged_int8_pv.py"
LAYOUT = "c8_paged_int8_pv_layout.h"


def register():
    cases = vector_issue.register()
    for k in CASES:
        assert cases.setdefault(k, cases["fast3"]) == cases["fast3"]
    return cases


def definitions(cfg):
    items = {k: list(CASES[k]) for k in cfg["vector_study"] if k in CASES}
    if not items:
        return None
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "anchor": "fast3",
        "switches": items,
    }


def verify(cfg):
    register()
    vector_issue.verify(cfg)
    assert cfg.get("page_pipeline") == definitions(cfg)


def two_slots(lower, layout, cube, vec):
    # A producer first waits for P(b-2), computes QK(b) and PV(b-2),
    # then releases the common slot. QK/P and PV results are disjoint.
    # The consumer reads both, writes P(b), and performs the merge b-2.
    # Preserve the four-slot FP32 coefficient ring and the two-half DMA
    # score alternation for wide scores. They have separate lifetimes.
    one = vector_issue.replace_one
    start = lower.index('    if event in ("qk", "p", "pv"):')
    end = lower.index("    if second is None:", start)
    lower = lower[:start] + lower[end:]
    lower = one(
        lower,
        '    body += "%earlier = arith.subi %bands, %three : i32\\n" + run_pv(cube, "%earlier")\n',
        "",
    )
    assert lower.count("%three") == 3
    lower = lower.replace("%three", "%two")
    lower = one(lower, "sgt, %band, %two", "sgt, %band, %one")
    layout = one(layout, "core * 3 + band % 3", "core * 3 + band % 2")
    cube = one(cube, "const int prev = band - 3;", "const int prev = band - 2;")
    cube = one(
        cube, "bool first = band == 3 + PV_FIRST;", "bool first = band == 2 + PV_FIRST;"
    )
    for op, count in ((">=", 2), (">", 1), ("-", 2)):
        old = f"band {op} 3"
        assert vec.count(old) == count
        vec = vec.replace(old, f"band {op} 2")
    vec = one(vec, "three slots earlier", "two slots earlier")
    return lower, layout, cube, vec


def drain_vector(text):
    # The previous tile has completed all score DMA and merge operations.
    # Map the residual 2/3 partials to disjoint 16 KiB slices. This lets
    # MTE2 load the next one while V consumes the preceding one. Only the
    # cast target and accumulator are reused and both live on PIPE_V.
    one = vector_issue.replace_one
    first = text.index("void _mlir_ciface_flagos_paged_pv_add(")
    last = text.index("extern ", first)
    frag = text[first:last]
    frag = one(
        frag,
        "auto *part16 = scratch<__fp16>(PvHalf);",
        """constexpr int Bytes = Channels * 2;
        static_assert(Bytes == 16384 && PvHalf + 3 * Bytes <= 192 * 1024);
        auto *part16 = scratch<__fp16>(PvHalf + (band % 3) * Bytes);""",
    )
    frag = one(frag, "pipe_barrier(PIPE_ALL);", "pipe_barrier(PIPE_V);")
    return text[:first] + frag + text[last:]


def drain_cube(text, depth):
    # During the drain, the only shared resource still live after a FIX
    # store is L0C. MTE1 and MTE2 are free to work on the next P and V.
    # Consume the event on M (before MAD), including for the final FP16
    # page. That last page retains its full barrier before the next QK.
    # A depth-d ring yields d-1 interior (INT8) pages, then one edge.
    one = vector_issue.replace_one
    assert depth in (2, 3)
    first = text.index("void _mlir_ciface_flagos_paged_pv_product(")
    last = text.index("// One 128x128", first)
    frag = text[first:last]
    frag = one(
        frag,
        "    if (protect(band, visible)) {",
        f"""    static_assert(PV_RECENT == 1 && PV_FIRST == 1);
    if ((band + {depth - 1}) * BandKeys >= visible)
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    if (protect(band, visible)) {{""",
    )
    frag = one(
        frag,
        "    pipe_barrier(PIPE_ALL);\n#endif",
        "    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);\n#endif",
    )
    return text[:first] + frag + text[last:]


def load_once(cube):
    # No MAD in the QK-only prologue writes L0A. The first mixed page
    # uses protected_product at offset 32768 and the later mixed stripes
    # likewise keep the query at [0,16384) intact.
    first = cube.index("        load_cbuf_to_ca(left, query,")
    last = cube.index("        set_quant_pre(ScoreScale);", first)
    frag = cube[first:last]
    assert "PIPE_MTE1, PIPE_M" in frag
    return (
        cube[:first] + "        if (band == 0) {\n" + frag + "        }\n" + cube[last:]
    )


def apply(source, switches):
    assert len(switches) == len(set(switches)) and set(switches) <= {
        "two",
        "keepq",
        "c",
        "v",
    }
    if not switches:
        return
    files = [source / key for key in (LOWER, LAYOUT, CUBE, VECTOR)]
    before = [f.read_text() for f in files]
    lower, layout, cube, vec = before
    if "two" in switches:
        lower, layout, cube, vec = two_slots(lower, layout, cube, vec)
    if "c" in switches:
        cube = drain_cube(cube, 2 if "two" in switches else 3)
    if "keepq" in switches:
        cube = load_once(cube)
    if "v" in switches:
        vec = drain_vector(vec)
    for f, old, new in zip(files, before, (lower, layout, cube, vec)):
        if old != new:
            f.write_text(new)


def specialize(source, name):
    if name in CASES:
        apply(source, CASES[name])
