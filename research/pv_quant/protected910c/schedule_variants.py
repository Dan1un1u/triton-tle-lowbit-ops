"""Registry of immutable PV screening generators, including affine block spacing.

The earlier paired runs record the exact bytes of their own generators.
This extension only records itself when a new instruction is selected.
"""

from hashlib import sha256
from pathlib import Path

import affine_issue
import schedule_mix
from schedule_recipes import PLACEMENTS, STRIDES


def register():
    cases = affine_issue.register()
    for name, (parent, stride) in STRIDES.items():
        assert name.isidentifier() and name.isascii() and name.startswith("stride")
        assert parent in affine_issue.BATCHES and stride in (2, 4)
        _, _, overlay = affine_issue.BATCHES[parent]
        if overlay:
            assert not schedule_mix.classify(schedule_mix.CASES[overlay], 32768)[
                "stripe"
            ]
        assert cases.setdefault(name, cases["fast3"]) == cases["fast3"]
    for name, (parent, step, acc) in PLACEMENTS.items():
        assert name.isidentifier() and name.isascii() and name.startswith("place_")
        assert parent in affine_issue.BATCHES or parent in STRIDES
        _displacements(step, acc)
        assert cases.setdefault(name, cases["fast3"]) == cases["fast3"]
    return cases


def _displacements(step, acc):
    # After selecting Q scales, bytes 512..767 are unused. The timer,
    # if enabled, ends at 512. The phase table starts at byte 768.
    # The extra 256 B between V scales and numerator can now separate
    # the input streams of the FP32 multiply-add in either layout.
    assert 0 <= acc <= step <= 256 and step % 32 == acc % 32 == 0
    return (256 - step, 256 + 8192 - acc)


def definitions(cfg):
    placements = {
        n: list(PLACEMENTS[n]) for n in cfg["vector_study"] if n in PLACEMENTS
    }
    roots = set(cfg["vector_study"]) | {v[0] for v in placements.values()}
    selected = {n: list(STRIDES[n]) for n in roots if n in STRIDES}
    if not selected and not placements:
        return None
    register()
    parents = sorted(
        {v[0] for v in selected.values()}
        | {v[0] for v in placements.values() if v[0] not in STRIDES}
    )
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "plans": selected,
        "placements": placements,
        "parents": affine_issue.definitions(cfg | {"vector_study": parents}),
    }


def verify(cfg):
    register()
    affine_issue.verify(cfg)
    assert cfg.get("affine_stride") == definitions(cfg)


def offset(x, stride):
    # 32 blocks of sixteen FP16 values make up one row. Each VMADD
    # touches eight of those blocks, with broadcasts unchanged.
    row, within = divmod(x, 512)
    column, lane = divmod(within, 128)
    assert lane == 0 and 0 <= row < 64
    return row * 512 + (column // stride) * 128 * stride + (column % stride) * 16


def _place(path, step, acc):
    step_base, acc_base = _displacements(step, acc)
    old = """constexpr int Mass = ValueScale + 512;
constexpr int BandStep = Mass + 256;
constexpr int Numerator = BandStep + 8192;
constexpr int PvHalf = Numerator + 32768;"""
    new = f"""constexpr int Mass = QueryStage + 512;
constexpr int BandStep = ValueScale + 512 + {step_base};
constexpr int Numerator = ValueScale + 512 + {acc_base};
constexpr int PvHalf = ValueScale + 512 + 256 + 8192 + 32768;
static_assert(Mass + 256 <= QueryStage + 768);
static_assert(BandStep >= ValueScale + 512);
static_assert(BandStep + 8192 <= Numerator);
static_assert(Numerator + 32768 <= PvHalf);"""
    text = path.read_text()
    assert text.count(old) == 1
    text = text.replace(old, new)
    marker = "    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(mass),"
    # All four coefficients are dead by the output stage. The row
    # broadcast writes 2048 B, so it must not use the 256 B row buffer.
    assert text.count(marker) == 1
    assert text.index(marker) > text.index("_mlir_ciface_flagos_paged_pv_output")
    text = text.replace(marker, "    mass = scratch<float>(BandStep);\n" + marker)
    path.write_text(text)


def specialize(src, name):
    if name in PLACEMENTS:
        base, step, acc = PLACEMENTS[name]
        specialize(src, base)
        _place(src / "c8_paged_int8_pv_vector.cce", step, acc)
        return
    if name not in STRIDES:
        affine_issue.specialize(src, name)
        return
    base, stride = STRIDES[name]
    affine_issue.specialize(src, base)
    rows, col, _ = affine_issue.BATCHES[base]
    path = src / "c8_paged_int8_pv_vector.cce"
    code = path.read_text()
    original = []
    new = []
    for x, c, n, pitch in affine_issue.calls(rows, col, False):
        assert pitch == 32
        original.append(
            f"        vmadd(x + {x}, coeff + {c}, bc + {c}, {n}, 1, 0, 0, 32, 1, 1);\n"
        )
        new.append(
            f"        vmadd(x + {offset(x, stride)}, coeff + {c}, bc + {c}, {n}, {stride}, 0, 0, 32, 1, 1);\n"
        )
    assert code.count("".join(original)) == 1
    path.write_text(code.replace("".join(original), "".join(new)))
