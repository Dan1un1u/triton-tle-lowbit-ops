"""Probe a half-ULP average shift in the historical P encoder of C8.

Use a disposable copy. The two transforms differ only in which columns
receive the alternate shift. Change the independent PyTorch oracle as well.
All zero points, prefix contributions, partial sums and fine pages are fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
from pathlib import Path

VECTOR = Path("kernels/c8_paged_int8_pv_vector.cce")
ORACLE = Path("contract.py")
PINS = {
    3: {
        VECTOR: "9119315477975db63b1d6824cc79b3b9eef5ea864bbac376e9f3667f4a4c79b3",
        ORACLE: "754cc838543af4b3b183a7853484a46a461c1a1de3d0c01b603eb0f4347072ab",
    },
    6: {
        VECTOR: "b16c0aa82a75286ca6d7973dc569ba54598ce5cbdd8717446ed522e90e4ac9a7",
        ORACLE: "123eefb27472db198080c4dea121178d7db54fbf5d0714f0df11377028481d49",
    },
}


def one(s, before, after):
    if s.count(before) != 1:
        raise ValueError(f"expected original source at {before!r}")
    return s.replace(before, after)


def vector(s, mode):
    old = """            vadds(x, x, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);
            vadds(x + 16384, x + 16384, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);"""
    s = one(s, "Only the history subtracts 127.5 before a floor conversion.",
            "History alone alternates two local shifts before the floor.")
    if mode == "page":
        repl = """            __fp16 phase = static_cast<__fp16>((band & 1) ? -127.4375f : -127.5f);
            vadds(x, x, phase, 128, 1, 1, 8, 8);
            vadds(x + 16384, x + 16384, phase, 128, 1, 1, 8, 8);"""
    elif mode == "key":
        # One 256-byte constant in a slot previously used to load Q scales.
        pair = int.from_bytes(struct.pack("<ee", -127.5, -127.4375), "little")
        if pair != 0xD7F7D7F8:
            raise ValueError("unexpected half-precision constants")
        mark = "    vector_dup(scratch<float>(Mass), 0.f, 1, 1, 1, 8, 0);"
        s = one(s, mark, """    // Q gather is complete. mean ends at +1536. Q coefficients start at +1792.
    // Alternate two FP16 shifts along the contiguous key dimension.
    static_assert(Dim * sizeof(float) <= 512 && QueryStage + 1792 + 128 <= Coefficients);
    vector_dup(scratch<uint32_t>(QueryStage + 1536), uint32_t{0xd7f7d7f8}, 1, 1, 1, 8, 0);
""" + mark)
        repl = """            auto *phase = scratch<__fp16>(QueryStage + 1536);
            vadd(x, x, phase, 128, 1, 1, 1, 8, 8, 0);
            vadd(x + 16384, x + 16384, phase, 128, 1, 1, 1, 8, 8, 0);"""
    else:
        raise ValueError(mode)
    return one(s, old, repl)


def oracle(s, mode):
    order = {"key": "torch.arange(e.shape[-1])", "page": "torch.arange(e.shape[1])[None, :, None]"}
    old = "    q = (e - 127.5).floor().clamp(-128, 127).float() + 128"
    return one(s, old, f"""    index = {order[mode]}
    shift = torch.where(index % 2 == 0, 127.5, 127.4375).half()
    q = (e - shift).floor().clamp(-128, 127).float() + 128""")


def stage(src, mode, dest):
    texts = {p: (src / p).read_text(encoding="utf8") for p in (VECTOR, ORACLE)}
    sums = {p: hashlib.sha256(t.encode("utf8")).hexdigest() for p, t in texts.items()}
    if sums not in PINS.values():
        raise ValueError("require the original D3 or D6 kernel and contract")
    texts[VECTOR] = vector(texts[VECTOR], mode)
    texts[ORACLE] = oracle(texts[ORACLE], mode)
    compile(texts[ORACLE], str(ORACLE), "exec")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (dest / "kernels").mkdir()
    for grp in (src, src / "kernels"):
        for f in grp.iterdir():
            if not f.is_file() or f.suffix not in {".py", ".h", ".cce"}:
                continue
            rel = f.relative_to(src)
            if rel in texts:
                (dest / rel).write_bytes(texts[rel].encode("utf8"))
            else:
                shutil.copyfile(f, dest / rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mode", choices=["key", "page"])
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    stage(a.source.resolve(strict=True), a.mode, a.dest)


if __name__ == "__main__":
    main()
