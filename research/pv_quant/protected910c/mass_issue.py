"""Test whether the row denominator update can overlap probability packing.

Input maxima, exponent arguments, rounding masks, V codes and accumulation
order are fixed. A deferred factor of two is only a candidate. It must
still pass the byte-level, boundary and independent accuracy checks.
"""

from hashlib import sha256
from pathlib import Path

import affine_issue
import schedule_mix
import schedule_variants
from schedule_recipes import MASS_STUDY


def register():
    cases = schedule_variants.register()
    for name, (base, early, defer, split) in MASS_STUDY.items():
        assert name.isidentifier() and name.isascii() and name.startswith("denom_")
        assert (
            base in schedule_mix.CASES
            or base in affine_issue.BATCHES
            or base in schedule_variants.PLACEMENTS
        )
        assert all(isinstance(f, bool) for f in (early, defer, split)) and (
            early or defer or split
        )
        assert cases.setdefault(name, cases["fast3"]) == cases["fast3"]
    return cases


def definitions(cfg):
    selected = {n: list(MASS_STUDY[n]) for n in cfg["vector_study"] if n in MASS_STUDY}
    if not selected:
        return None
    register()
    parents = cfg | {"vector_study": sorted({v[0] for v in selected.values()})}
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "plans": selected,
        "mix": schedule_mix.definitions(parents),
        "batch": affine_issue.definitions(parents),
        "layout": schedule_variants.definitions(parents),
    }


def verify(cfg):
    register()
    schedule_variants.verify(cfg)
    assert cfg.get("mass_strategy") == definitions(cfg)


def _once(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def _interleave(s):
    # vcadd still sees .5*((x0+x1)+(x2+x3)). The second half of P is
    # independent of the temporary reduced sums and the first half of P.
    first = "            vadd(x, x, order, 128, 1, 1, 1 - PV_BROADCAST, 8, 8, 0);"
    second = "            vadd(x + 16384, x + 16384, order, 128, 1, 1, 1 - PV_BROADCAST, 8, 8, 0);"
    scale = "        vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);"
    # Only the ordinary row layout. Do not edit the inactive block sum arm.
    a = s.index("#if PV_PAIR_DEN\n")
    b = s.index("    tick(10);", a)
    region = s[a:b]
    region = _once(region, first + "\n" + second, first)
    region = _once(
        region, scale, scale + "\n        if (!edge) {\n" + second + "\n        }"
    )
    return s[:a] + region + s[b:]


def specialize(src, name):
    if name not in MASS_STUDY:
        schedule_variants.specialize(src, name)
        return
    base, early, defer, split = MASS_STUDY[name]
    schedule_variants.specialize(src, base)
    f = src / "c8_paged_int8_pv_vector.cce"
    code = f.read_text()
    assert "PV_PAIR_DEN == 0" in code
    a = code.index("    tick(11);")
    start = code.index("    set_vector_mask(0,", a)
    stop = code.index("    tick(12);", start)
    mask = "    set_vector_mask(0, 0xffffffffffffffffULL);\n"
    convert = "    vconv_f162f32(m32, rs, 1, 1, 1, 8, 4);\n"
    add = "    vadd(m32, m32, m32, 1, 1, 1, 1, 8, 8, 8);\n"
    barrier = "    pipe_barrier(PIPE_V);\n"
    assert code[start:stop].startswith(mask + convert) and add in code[start:stop]
    assert code[:start].endswith(barrier)
    code = (
        code[:start]
        + mask
        + ("" if early else convert + barrier)
        + ("" if defer else add + barrier)
        + code[stop:]
    )
    if early:
        # The previous vcadd has retired. Do not alter P while reading rs.
        at = "    tick(10);\n"
        code = _once(
            code, at, at + mask + convert + "    set_vector_mask(Mask, Mask);\n"
        )
    if defer:
        # Powers of two commute with normal FP32 arithmetic. For extreme
        # inputs, actual output and fallback decisions must still be compared.
        code = _once(
            code,
            "vmuls(compact, mass, 1.f / 127.f,",
            "vmuls(compact, mass, 2.f / 127.f,",
        )
    if split:
        code = _interleave(code)
    f.write_text(code)
