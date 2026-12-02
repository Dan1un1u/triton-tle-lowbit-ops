"""Use output column as the outer tile index in both halves of the atomic GEMM."""
import argparse
from hashlib import sha256
from pathlib import Path

from prepare_run import replace_line


PIN = "82dbb14ede52097ae104a5f9d3373b6352cf2a6230d4917dc8ce2413a237a7a0"
AIV = "  func.func @grouped_live_mix_aiv("


def transpose(raw):
    assert sha256(raw).hexdigest() == PIN
    cube, vector = raw.decode().split(AIV)
    for source, total, row, col in ((cube, "%5", "%7", "%8"), (vector, "%8", "%10", "%11")):
        old = (f"      {row} = arith.divsi %arg16, %c8_i32 : i32\n"
               f"      {col} = arith.remsi %arg16, %c8_i32 : i32")
        new = (f"      {row} = arith.remsi %arg16, {total} : i32\n"
               f"      {col} = arith.divsi %arg16, {total} : i32")
        yield replace_line(source, old, new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cube, vector = transpose(args.source.read_bytes())
    args.output.write_bytes((cube + AIV + vector).encode())

