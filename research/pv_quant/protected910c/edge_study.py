"""Move edge DMA across independent Vector work without changing any math."""

from hashlib import sha256
from pathlib import Path

import affine_issue
import carry_study

PLANS = {
    f"{label}_{tag}": (base, mask, early)
    for tag, base in (
        ("wide", "batch_tide8"),
        ("narrow", "batch_plus8"),
        ("joined_wide", "join_wide"),
        ("joined_narrow", "join_narrow"),
    )
    for label, mask, early in (
        ("preload", True, False),
        ("emit", False, True),
        ("edges", True, True),
    )
}
KERNEL = "c8_paged_int8_pv_vector.cce"


def register():
    cases = carry_study.register()
    for name, (base, *_) in PLANS.items():
        assert cases.setdefault(name, cases[base]) == cases[base]
    return cases


def definitions(cfg):
    selected = {n: list(PLANS[n]) for n in cfg["vector_study"] if n in PLANS}
    if not selected:
        return None
    register()
    ctx = cfg["standalone_context"]
    assert ctx in (16384, 24576, 32768)
    assert all(n.endswith("wide" if ctx == 16384 else "narrow") for n in selected)
    bases = sorted({item[0] for item in selected.values()})
    base_cfg = cfg | {"vector_study": bases}
    return {
        "plans": selected,
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "base": affine_issue.definitions(base_cfg),
        "carry": carry_study.definitions(base_cfg),
    }


def verify(cfg):
    register()
    carry_study.verify(cfg)
    assert cfg.get("edge_dma") == definitions(cfg)


def prefetch(text):
    """The last page always puts its widened scores in X16.

    The 32 KiB directly below X16 is no longer needed after the byte
    expansion. On the wide path the last score starts at X16 too. Order
    the mask DMA after all prior Vector users of that slice but before
    the row scale multiply. Both heads of one query share the same mask.
    """
    test = "    if ((band + 1) * Keys >= absolute_start + TileTokens) {\n"
    start = text.index(test, text.index("    tick(2);"))
    wait = text.index("        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);", start)
    issue = text[start:wait]
    local = "        auto *mask = scratch<__fp16>(InputU8);\n"
    assert local in issue and "copy_gm_to_ubuf(mask," in issue
    assert "set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);" in issue
    pos = text.index("    tick(2);")
    assert text.index("vconv_s82f16(x + 16384, codes + 16384,") < pos < start
    assert "upper = ((absolute_start / Keys - band) & 1) == 0" in text[:pos]
    return text[:pos] + issue + "    }\n" + text[pos:start] + test + local + text[wait:]


def emit(text):
    """Start the FP16 store once exp has completed.

    MTE3 and the denominator reduction are both readers of x. Wait on
    the previous handoff before Vector or the next DMA can reuse x.
    Integer pages still produce their codes after the denominator reads.
    """
    first = text.index("    if (edge) {", text.index("    tick(10);"))
    end = text.index("        // This page is about to free X16", first)
    store = text[first:end]
    assert store.count("copy_ubuf_to_gm(") == 1 and ", x, 0," in store
    alt = text.index("    } else {\n        vconv_f162s8f(", end)
    old = "#ifdef PV_INNER_FLOAT\n    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);\n#endif"
    assert text.count(old) == 1
    pos = text.index("    tick(7);")
    assert text.index("    vexp(x + 16384,") < pos < first
    body = (
        text[:pos]
        + store
        + "        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);\n    }\n"
        + text[pos:first]
        + "    if (!edge) {\n"
        + text[alt + len("    } else {\n") :]
    )
    return body.replace(
        old, "    if (edge)\n        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);"
    )


def specialize(src, name):
    if name not in PLANS:
        carry_study.specialize(src, name)
        return
    base, mask, early = PLANS[name]
    carry_study.specialize(src, base)
    path = src / KERNEL
    text = path.read_text()
    if mask:
        text = prefetch(text)
    if early:
        text = emit(text)
    path.write_text(text)
