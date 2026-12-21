"""Shorten vector dependence chains on the selected two score layouts.

Both row-major and striped score layouts are covered. Each vmadd explicitly
describes its 8 rows and block stride. Its footprint must stay inside the
slice whose exponential will be issued in the next wave.
"""

import re
from hashlib import sha256
from pathlib import Path
from textwrap import indent

import affine_issue
import edge_study

# number of contiguous spans, exp operations per span, merge rows, flip inputs
MODES = {
    "chop": (1, 8, 0, False),
    "lead2": (2, 1, 0, False),
    "lead4": (4, 1, 0, False),
    "braid2": (2, 4, 0, False),
    "braid4": (4, 2, 0, False),
    "braid8": (8, 1, 0, False),
    "add4": (0, 0, 4, False),
    "add8": (0, 0, 8, False),
    "add16": (0, 0, 16, False),
    "add32": (0, 0, 32, False),
    "flip8": (0, 0, 8, True),
    "flip64": (0, 0, 64, True),
}
PLANS = {
    f"{label}_{tag}": (base, *specific)
    for tag, base in (("wide", "batch_tide8"), ("narrow", "batch_plus8"))
    for label, specific in MODES.items()
}
KERNEL = edge_study.KERNEL


def register():
    cases = edge_study.register()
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
    return {
        "plans": selected,
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "base": affine_issue.definitions(cfg | {"vector_study": bases}),
    }


def verify(cfg):
    register()
    edge_study.verify(cfg)
    assert cfg.get("waves") == definitions(cfg)


VMADD = re.compile(
    r"        vmadd\(x \+ (\d+), coeff \+ (\d+), bc \+ (\d+), 8, 1, 0, 0, (\d+), 1, 1\);"
)


def generate(lines, spans, pieces):
    """Emit the affine and exp stages in a dependency-safe order."""
    assert spans in (1, 2, 4, 8) and pieces > 0
    assert 256 % (spans * pieces) == 0 and (32 // spans) % pieces == 0
    width = 32768 // spans
    stage = [[] for _ in range(spans)]
    present = set()
    for line in lines:
        found = VMADD.fullmatch(line)
        assert found
        base, coeff, off, stride = map(int, found.groups())
        assert coeff == off and stride in (8, 32)
        j = base // width
        for i in range(8):
            begin = base + i * stride * 16
            assert begin % 128 == 0 and begin // width == j
            assert begin not in present
            present.add(begin)
            row = (begin // 128) % 64 if stride == 8 else begin // 512
            assert coeff + 16 * i == 16 * row
        stage[j].append(line)
    assert present == set(range(0, 32768, 128))
    step = width // pieces
    assert step % 128 == 0 and step // 128 <= 128
    for i in range(spans + 1):
        current = stage[i] if i < spans else []
        n = len(current) // pieces
        for k in range(pieces):
            if i:
                start = (i - 1) * width + k * step
                yield f"        vexp(x + {start}, x + {start}, {step // 128}, 1, 1, 8, 8);"
            yield from current[k * n : (k + 1) * n]
        yield "        pipe_barrier(PIPE_V);"


def waves(text, spans, pieces):
    start = text.index("    if (affine) {", text.index("    tick(5);"))
    other = text.index("    } else {", start)
    stop = text.index("    tick(7);", other)
    foot = text[other:stop]
    assert foot.count("vexp(") == 2 and foot.count("    tick(6);") == 1
    close = "    }\n"
    end = text.index(close + "    pipe_barrier(PIPE_V);", other, stop)
    edge = text[end + len(close) : stop]
    lines = [line for line in text[start:other].splitlines() if "vmadd(" in line]
    work = "\n".join(generate(lines, spans, pieces))
    return (
        text[:start]
        + "    if (affine) {\n"
        + work
        + "\n"
        + text[other:end]
        + indent(edge, "    ")
        + "    }\n"
        + text[stop:]
    )


def merge(text, rows, flip):
    start = text.index("        vmla(acc, part32, pc, 64, 2, 2, 0, 16, 16, 1);")
    end = text.index("        pipe_barrier(PIPE_V);", start)
    assert text[start:end].count("vmla(") == 2 and rows in (4, 8, 16, 32, 64)
    seq = []
    for row in range(0, 64, rows):
        for lane in (0, 8):
            idx = 128 * row + lane
            p = f"part32 + {idx}"
            c = f"pc + {8 * row}"
            if flip:
                src = f"{c}, {p}, {rows}, 2, 0, 2, 16, 1, 16"
            else:
                src = f"{p}, {c}, {rows}, 2, 2, 0, 16, 16, 1"
            seq.append(f"        vmla(acc + {idx}, {src});\n")
    return text[:start] + "".join(seq) + text[end:]


def specialize(src, name):
    if name not in PLANS:
        edge_study.specialize(src, name)
        return
    base, spans, pieces, rows, flip = PLANS[name]
    edge_study.specialize(src, base)
    path = src / KERNEL
    text = path.read_text()
    if spans:
        text = waves(text, spans, pieces)
    if rows:
        text = merge(text, rows, flip)
    path.write_text(text)
