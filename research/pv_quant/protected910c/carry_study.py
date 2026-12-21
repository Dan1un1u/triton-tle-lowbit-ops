"""Probe overlap between the final PV pages and the next query's first QKs."""

from hashlib import sha256
from pathlib import Path

import affine_issue
import mass_issue

LOWER = "lower_c8_paged_int8_pv.py"
KERNEL = "c8_paged_int8_pv_cube.cce"
TEMPLATE = Path(__file__).with_name("carry_lower.py")
PLANS = {
    "next_wide": ("batch_tide8", False),
    "join_wide": ("batch_tide8", True),
    "next_narrow": ("batch_plus8", False),
    "join_narrow": ("batch_plus8", True),
}


def register():
    table = mass_issue.register()
    for name, (base, _) in PLANS.items():
        assert table.setdefault(name, table[base]) == table[base]
    return table


def definitions(cfg):
    selected = {n: list(PLANS[n]) for n in cfg["vector_study"] if n in PLANS}
    if not selected:
        return None
    register()
    ctx = cfg["standalone_context"]
    assert ctx in (16384, 24576, 32768)
    assert all(n.endswith("wide" if ctx == 16384 else "narrow") for n in selected)
    bases = sorted({item[0] for item in selected.values()})
    return {
        "plans": selected,
        "sources": {
            p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (Path(__file__), TEMPLATE)
        },
        "base": affine_issue.definitions(cfg | {"vector_study": bases}),
    }


def verify(cfg):
    register()
    mass_issue.verify(cfg)
    assert cfg.get("carry_tasks") == definitions(cfg)


def adjust_cube(text):
    """Reuse the selected kernel's exact layouts and striped math.

    The previous task supplies P and V. The new task supplies Q and K.
    On the first carried page load the new query into L0A and set the
    QK conversion scale. The second page closes the double buffer.
    """
    start = text.index(
        "        auto *score = ", text.index("_mlir_ciface_flagos_paged_pv_mix(")
    )
    old = text[start:]
    part = old[: old.index("        // Earlier QK-only")]
    core = old[old.index("#ifdef PV_INNER_FLOAT") :]
    assert part.count("band * 2 + kvhead") == 1
    part = part.replace("band * 2 + kvhead", "band * 2 + next_kvhead")
    assert "fused_stripe(" in core and "float_stripe(" in core
    return (
        text
        + """
extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_paged_pv_carry(
        Bytes *key, View<__gm__ __bf16 *> *values, Bytes *workspace,
        int32_t core, int32_t prev, int32_t kvhead, int32_t old_bands, int32_t next_kvhead) {
        const int band = prev % 3;
        const bool first = prev + 3 == old_bands;
        const bool last = prev + 2 == old_bands;
        if (first) {
            auto *query = reinterpret_cast<__cbuf__ int8_t *>(QueryL1Address);
            auto *left = reinterpret_cast<__ca__ int8_t *>(0);
            load_cbuf_to_ca(left, query, 0, TileRows * Dim / Fractal, 1, 0, 0, 0, inc);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            set_quant_pre(ScoreScale);
        }
"""
        + part
        + core
    )


def specialize(src, name):
    if name not in PLANS:
        mass_issue.specialize(src, name)
        return
    base, fused = PLANS[name]
    mass_issue.specialize(src, base)
    if fused:
        cube = src / KERNEL
        cube.write_text(adjust_cube(cube.read_text()))
    lower = src / LOWER
    text = lower.read_text()
    hook = "\ndef lower(raw):"
    assert text.count(hook) == 1 and "scf.for %launch_id" in text
    decl = (
        'OPS["carry"] = ("AIC", ("%key", "%value", "%scratch", "i32", "i32", "i32", "i32", "i32"), "()")\n'
        if fused
        else ""
    )
    insert = (
        TEMPLATE.read_text()
        + "\n"
        + decl
        + "_separate = entry_body\n"
        + "def entry_body(cube):\n"
        + "    assert ADVANCE\n"
        + "    body = _separate(cube)\n"
        + f"    return transform(body, call, synchronization, run_qk, run_pv, fused={fused}) if cube else body\n"
    )
    lower.write_text(text.replace(hook, insert + hook))
