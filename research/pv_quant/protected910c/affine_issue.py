"""Measure how many independent 512-key rows to scale per VMADD.

The same 4*64 operations cover each 128-lane stripe with the original
coefficient and offset vectors. Only the instruction partition changes.
"""

from hashlib import sha256
from pathlib import Path

import schedule_mix
from schedule_recipes import BATCHES


def calls(rows, column, stripe):
    assert 1 <= rows <= 64
    blocks = [(r, c) for r in range(0, 64, rows) for c in range(4)]
    if column:
        blocks.sort(key=lambda pair: pair[1])
    pitch = 128 if stripe else 512
    for row, col in blocks:
        x = row * pitch + col * (8192 if stripe else 128)
        yield x, row * 16, min(64 - row, rows), pitch // 16


def register():
    variants = schedule_mix.register()
    for name, (rows, column, base) in BATCHES.items():
        assert name.startswith("batch") and name.isascii() and name.isidentifier()
        assert 1 <= rows <= 64 and isinstance(column, bool)
        assert not base or base in schedule_mix.CASES
        if base:
            assert not set(schedule_mix.CASES[base]).intersection(
                ("colaffine", "rows8")
            )
        assert variants.setdefault(name, variants["fast3"]) == variants["fast3"]
    return variants


def definitions(cfg):
    selected = {k: list(BATCHES[k]) for k in cfg["vector_study"] if k in BATCHES}
    if not selected:
        return None
    register()
    bases = sorted({base for _, _, base in selected.values() if base})
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "plans": selected,
        "mix": schedule_mix.definitions(cfg | {"vector_study": bases}),
    }


def verify(cfg):
    register()
    schedule_mix.verify(cfg)
    assert cfg.get("affine_issue") == definitions(cfg)


def specialize(source, name):
    if name not in BATCHES:
        schedule_mix.specialize(source, name)
        return
    rows, column, base = BATCHES[name]
    striped = False
    if base:
        schedule_mix.specialize(source, base)
        striped = bool(schedule_mix.classify(schedule_mix.CASES[base], 32768)["stripe"])
    path = source / "c8_paged_int8_pv_vector.cce"
    text = path.read_text()
    a = text.index("        constexpr int rows = 16;")
    b = text.index("    } else {", a)
    assert text[a:b].count("vmadd(") == 1
    assert ("(i & 3) * 8192" in text[a:b]) == striped
    assert ("(i & 3) * 128" in text[a:b]) != striped
    code = "".join(
        f"        vmadd(x + {x}, coeff + {c}, bc + {c}, {n}, 1, 0, 0, {step}, 1, 1);\n"
        for x, c, n, step in calls(rows, column, striped)
    )
    path.write_text(text[:a] + code + text[b:])
