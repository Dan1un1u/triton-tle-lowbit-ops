"""U changes only the private trial's guarded 8192-row add-and-norm raw kernel.

Keep the FP32 energy. Convert the residual to BF16 with nearest/ties away
before applying the inverse RMS, then multiply by gamma and round once.
The same residual bits are also the residual output. No extra GM transfers.
"""
import hashlib
from pathlib import Path


SRC = Path("src/lowbit_ops/backends/kunlun_p800")
DEST = Path("shared/backends/kunlun_p800")
RAW = "rmsnorm_mixed_guarded.xpu"
SYMBOL = "p800_add_norm_quant_aligned"
FILES = (RAW, "rmsnorm_mixed_guarded.py", "rmsnorm_mixed_guarded_entries.py")


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def aligned(filename, text):
    text = replace(text, "p800_add_norm_quant_guarded", SYMBOL)
    if filename != RAW:
        return text
    # These helpers are local to this .xpu file. The NaN path is retained.
    text = text.replace("rne_bits", "nearest_away_bits").replace("pair_rne", "pair_nearest_away")
    text = replace(text, "(bits + 0x7fffu + ((bits >> 16) & 1u))", "(bits + 0x8000u)")
    text = replace(text,
        """            const auto n0 = fp32(nearest_away_bits<FiniteSum>(low * inverse) << 16);
            const auto n1 = fp32(nearest_away_bits<FiniteSum>(high * inverse) << 16);""",
        """            const auto residual_bits = pair_nearest_away<FiniteSum>(low, high);
            const auto n0 = fp32(residual_bits << 16) * inverse;
            const auto n1 = fp32(residual_bits & 0xffff0000u) * inverse;""")
    return replace(text, "right + position, pair_nearest_away<FiniteSum>(low, high), -1);",
                   "right + position, residual_bits, -1);")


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
