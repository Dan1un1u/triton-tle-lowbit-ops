"""Skew only AIV UB addresses in the already allocated prefix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


SOURCE = "04300e368744f4a61e123774cb936665e7720dac577e1a0228ac57838a1aa99f"
VECTOR = "  func.func @token_prefill_carried_mix_aiv("
ALIGN_BYTES = 32
STRIPE_BYTES = 16 * ALIGN_BYTES
UB_BYTES = 192 * 1024
STARTS = (0, 256, 33024, 33280, 49664, 51712, 84480, 100864, 117248, 119296,
          152064, 168448, 168704, 185088, 185344, 185600)
END = 185696
PHASES = {
    # Separate both pairs of score/weight and weight/probability buffers.
    # Keep the simultaneous FP32 reads in the denominator on different halves.
    33280: 0, 51712: 8, 84480: 0,
    100864: 8, 119296: 0, 152064: 8,
}


def offsets(arm):
    if arm == "right":
        return {start: start + (256 if start >= 119296 else 0) for start in STARTS}
    assert arm == "convert"
    result = {}
    stop = 0
    for start, end in zip(STARTS, STARTS[1:] + (END,)):
        phase = PHASES.get(start, (start // ALIGN_BYTES) % 16)
        offset = stop + (phase * ALIGN_BYTES - stop) % STRIPE_BYTES
        result[start] = offset
        stop = offset + (end - start)
    assert stop <= UB_BYTES
    return result


def move(source, placement):
    cube, vector = source.split(VECTOR, 1)
    declaration_end = vector.index("\n") + 1
    dtypes = {"f32": 4, "f16": 2, "bf16": 2, "i1": 1}
    spans = dict(zip(STARTS, STARTS[1:] + (END,)))
    used = set()
    changed = set()

    def relocate(line):
        pointer = re.search(
            r"hivm\.hir\.pointer_cast\(%c(\d+)_i64\).*?memref<(\d+(?:x\d+)*)x(f32|f16|bf16|i1), #hivm.address_space<ub>>",
            line,
        )
        if pointer:
            start, shape, dtype = pointer.groups()
            start = int(start)
            size = dtypes[dtype]
            for dimension in shape.split("x"):
                size *= int(dimension)
            assert start in placement and start + size <= spans[start], (start, size)
            linked = [start]
            used.add(start)
        elif "func.call @flagos_gather_qscale(" in line:
            linked = [168704, 33024]
        elif "func.call @flagos_mask_causal_weights(" in line:
            candidates = re.findall(r"%c(\d+)_i64", line)
            assert len(candidates) == 1 and int(candidates[0]) in (51712, 119296)
            linked = [int(candidates[0])]
        else:
            return line
        for old in linked:
            new = placement[old]
            if new != old:
                operand = f"%c{old}_i64"
                assert line.count(operand) == 1, line
                line = line.replace(operand, f"%ub_{old}")
                changed.add(old)
        return line

    result = "".join(relocate(line) for line in vector[declaration_end:].splitlines(keepends=True))
    assert used == set(STARTS)
    assert all(placement[old] % ALIGN_BYTES == 0 for old in STARTS)
    for old, nxt in zip(STARTS, STARTS[1:]):
        assert placement[old] + (nxt - old) <= placement[nxt]
    assert placement[STARTS[-1]] + (END - STARTS[-1]) <= UB_BYTES
    constants = "".join(f"    %ub_{old} = arith.constant {placement[old]} : i64\n"
                        for old in sorted(changed))
    return cube + VECTOR + vector[:declaration_end] + constants + result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arm", choices=("right", "convert"), required=True)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    placement = offsets(args.arm)
    args.output.write_bytes(move(raw.decode(), placement).encode())
    print(json.dumps({"arm": args.arm, "offsets": placement}, sort_keys=True))
