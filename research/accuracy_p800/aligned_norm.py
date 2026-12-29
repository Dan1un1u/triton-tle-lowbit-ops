"""U changes only the private trial's SRAM 8192-row add-and-norm raw kernel.

Keep the FP32 energy. Convert the residual to BF16 with nearest/ties away
before applying the inverse RMS, then multiply by gamma and round once.
The same residual bits are also the residual output. No extra GM transfers.
"""
import hashlib
from pathlib import Path


SRC = Path("src/lowbit_ops/backends/kunlun_p800")
DEST = Path("shared/backends/kunlun_p800")
RAW = "rmsnorm_sram_codes.xpu"
SYMBOL = "p800_aligned_norm_encode_to_shared"
FILES = (RAW, "rmsnorm_mixed_guarded.py", "rmsnorm_sram_codes_entries.py")


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def aligned(filename, text):
    text = replace(text, "p800_norm_encode_to_shared", SYMBOL)
    if filename != RAW:
        return text
    # The production instantiation uses Halfword=false and EarlyResidual=false.
    # Retain the original square sum, scalar reciprocal and shared-memory codes.
    assert "normalize<true, true, false, false, false, true, true, false, false, false>" in text
    text = text.replace("rne<", "round_away<")
    text = replace(text, "uint32x16_t rne(", "uint32x16_t round_away(")
    text = replace(text, "(bits + 0x7fffu + ((bits >> 16) & 1u))", "(bits + 0x8000u)")
    text = replace(text,
        """            const auto n0 = PreGammaRne ? as_float(round_away<Finite>(a * inv) << 16) : a * inv;
            const auto n1 = PreGammaRne ? as_float(round_away<Finite>(b * inv) << 16) : b * inv;""",
        """            const auto r0 = round_away<Finite>(a);
            const auto r1 = round_away<Finite>(b);
            const auto n0 = as_float(r0 << 16) * inv;
            const auto n1 = as_float(r1 << 16) * inv;""")
    text = replace(text, "const auto z = round_away<Finite>(a) | (round_away<Finite>(b) << 16);",
                   "const auto z = r0 | (r1 << 16);")
    assert "rne<" not in text
    return text


def files(root, out, *, write):
    report = {}
    for name in FILES:
        src, dst = root / SRC / name, out / DEST / name
        assert not dst.is_symlink() and dst.resolve().is_relative_to(out.resolve())
        expected = aligned(name, src.read_text(encoding="utf-8")).encode()
        if write:
            assert dst.read_bytes() == src.read_bytes(), name
            assert dst.stat().st_nlink == 1
            dst.write_bytes(expected)
        assert dst.read_bytes() == expected
        report[name] = hashlib.sha256(expected).hexdigest()
    return report
