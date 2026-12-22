"""Build isolated arithmetic controls for C8's vector epilogue, leaving its ABI intact."""

from hashlib import sha256
from pathlib import Path
import sys

SOURCE = "3ecd38b52cc0567a666f2c274dcc207adfef5f6ded3669c64e76d909e9a3029c"
REC = "vrec(gate, aux, Repeats, 1, 1, 8, 8);"
MUL = "vmul(gate, up, gate, Repeats, 1, 1, 1, 8, 8, 8);"
BAR = "\n    pipe_barrier(PIPE_V);\n    "
NAMES = ("div", "newton", "peak")


def render(data):
    assert sha256(data).hexdigest() == SOURCE
    src = data.decode()
    old = REC + BAR + MUL
    assert src.count(old) == src.count("flagos_swiglu_band_32") == 1
    nr = BAR.join(
        [
            # Avoid inf * 0 for extremely negative gates. These values round to
            # zero in the FP16 activation with the normal operating ranges here.
            "vmins(aux, aux, 0x1p90f, Repeats, 1, 1, 8, 8, false, false);",
            REC,
            "vmul(aux, aux, gate, Repeats, 1, 1, 1, 8, 8, 8);",
            "vmuls(aux, aux, -1.0f, Repeats, 1, 1, 8, 8);",
            "vadds(aux, aux, 2.0f, Repeats, 1, 1, 8, 8);",
            "vmul(gate, gate, aux, Repeats, 1, 1, 1, 8, 8, 8);",
            MUL,
        ]
    )
    div = "vdiv(gate, up, aux, Repeats, 1, 1, 1, 8, 8, 8);"
    inverse = "vdiv(inverse, numerator, inverse, 1, 1, 1, 1, 8, 8, 8);"
    assert src.count(inverse) == 1
    # 127 * rcp(peak) instead of 127 / peak. Both follow CPU semantics
    # closely, except for ties in FP32 which matter for rounding to int.
    refine = BAR.join(
        [
            "vrec(numerator, inverse, 1, 1, 1, 8, 8);",
            "vmul(inverse, inverse, numerator, 1, 1, 1, 1, 8, 8, 8);",
            "vmuls(inverse, inverse, -1.0f, 1, 1, 1, 8, 8);",
            "vadds(inverse, inverse, 2.0f, 1, 1, 1, 8, 8);",
            "vmul(inverse, inverse, numerator, 1, 1, 1, 1, 8, 8, 8);",
            "vmuls(inverse, inverse, 127.0f, 1, 1, 1, 8, 8);",
        ]
    )
    for name in NAMES:
        text = src.replace(old, div if name == "div" else nr)
        if name == "peak":
            text = text.replace(inverse, refine)
        yield name, text.replace("flagos_swiglu_band_32", "flagos_swiglu_band_" + name)


if __name__ == "__main__":
    for name, text in render(Path(sys.argv[1]).read_bytes()):
        with (Path(sys.argv[2]) / (name + ".cce")).open("xb") as stream:
            stream.write(text.encode())
