"""Registry of immutable PV screening generators, including affine block spacing.

The earlier paired runs record the exact bytes of their own generators.
This extension only records itself when a new instruction is selected.
"""

from hashlib import sha256
from pathlib import Path

import affine_issue
import schedule_mix
from schedule_recipes import STRIDES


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
    return cases


def definitions(cfg):
    selected = {n: list(STRIDES[n]) for n in cfg["vector_study"] if n in STRIDES}
    if not selected:
        return None
    register()
    parents = sorted({v[0] for v in selected.values()})
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "plans": selected,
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


def specialize(src, name):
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
