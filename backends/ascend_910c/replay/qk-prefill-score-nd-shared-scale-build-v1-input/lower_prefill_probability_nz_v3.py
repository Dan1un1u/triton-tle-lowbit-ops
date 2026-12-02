"""Pad each probability column group by one 32-byte UB block during the cast."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

from lower_prefill_probability_nz_v2 import ACTIVE, UB, VECTOR, transform as strided_cast, verify_offsets


UB_CAPACITY = 192 * 1024
GROUP_PADDING = 8 * 32
SHIFTS = {
    100864: GROUP_PADDING,
    117248: GROUP_PADDING,
    119296: GROUP_PADDING,
    152064: GROUP_PADDING,
    168448: 2 * GROUP_PADDING,
    168704: 2 * GROUP_PADDING,
    185088: 2 * GROUP_PADDING,
    185344: 2 * GROUP_PADDING,
    185600: 2 * GROUP_PADDING,
}


def transform(original):
    cube, vector = strided_cast(original).split(VECTOR)
    shifts = "(?:" + "|".join(map(str, SHIFTS)) + ")"
    constant = re.compile(r"%c(" + shifts + r")_i64\b(?: = arith\.constant (\d+) : i64)?")

    def move(match):
        old = int(match[1])
        address = old + SHIFTS[old]
        label = f"%c{address}_i64"
        if match[2] is None:
            return label
        assert int(match[2]) == old
        return f"{label} = arith.constant {address} : i64"

    old_names = {int(match[1]) for match in constant.finditer(vector)}
    assert old_names == set(SHIFTS)
    vector = constant.sub(move, vector)
    for shape, enlarged, count in (("64x128", "65x128", 12), ("8192", "8320", 8)):
        source = f"memref<{shape}xbf16, {UB}>"
        assert vector.count(source) == count
        vector = vector.replace(source, f"memref<{enlarged}xbf16, {UB}>")

    # The transfers explicitly skip the pad in each column group.
    assert 84480 + 65 * 128 * 2 == 100864 + SHIFTS[100864]
    assert 152064 + SHIFTS[152064] + 65 * 128 * 2 == 168448 + SHIFTS[168448]
    assert 168704 + SHIFTS[168704] + 4096 * 4 == 185088 + SHIFTS[185088]
    assert 185600 + SHIFTS[185600] + 256 <= UB_CAPACITY
    return cube + VECTOR + vector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == ACTIVE
    verify_offsets()
    args.output.write_bytes(transform(raw.decode()).encode())
