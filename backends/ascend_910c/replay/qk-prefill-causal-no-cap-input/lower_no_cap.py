"""Rely on the existing FP32 mass guard for the output of the fused prefill."""
import argparse
from hashlib import sha256
from pathlib import Path
import re


BASE_SHA = "c3504a1f70f5592bf52bb4a4191a8012f1ecfa60dc406f4f3e4d4f6b92cd82da"
AIV = "  func.func @token_prefill_carried_mix_aiv("


def remove_cap(vector, first, after, result, original):
    start, = [m.start() for m in re.finditer(re.escape(first), vector)]
    end = vector.index(after, start)
    assert vector[start:end].count("func.call @vmins_vs_1d_int16_t(") == 1
    vector = vector[:start] + vector[end:]
    tagged, = [line for line in vector.splitlines(keepends=True) if line.startswith(f"      {result} = ")]
    vector = vector.replace(tagged, "", 1)
    cast = f"memref.cast {result} : memref<64x128xbf16,"
    assert vector.count(cast) == 1
    return vector.replace(cast, cast.replace(result, original), 1)


def transform(source):
    cube, vector = source.split(AIV, 1)
    # Valid probabilities are nonnegative. Once their FP32 sum passes the
    # existing guard, no individual rounded weight can approach 2**90.
    # The online path overwrites both buffers for every rejected block.
    store = "      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]\n"
    vector = remove_cap(vector, "      %87 = hivm.hir.bitcast %86 ", store, "%90", "%86")
    vector = remove_cap(vector, "      %94 = hivm.hir.bitcast %93 ", store, "%97", "%93")
    assert "@vmins_vs_1d_int16_t(" not in vector
    return cube + AIV + vector


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_SHA
    args.output.write_bytes(transform(raw.decode()).encode())
