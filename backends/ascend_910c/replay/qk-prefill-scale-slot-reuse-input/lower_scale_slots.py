"""Stage both scale slots after one reuse wait per QK page pair."""
import argparse
from hashlib import sha256
from pathlib import Path
import re


BASE_SHA = "a2b32e6674722ce27708f5a7bfb1e276e01e8289a24577ed186b851dc1786d6a"
AIV = "  func.func @token_prefill_carried_mix_aiv("
SYMBOLS = {
    "flagos_qk_stage_k": "flagos_qk_stage_k_odd",
    "flagos_qk_deq_k_f16": "flagos_qk_deq_k_f16_odd",
}


def replace_line(source, predicate, update):
    old, = (line for line in source.splitlines(keepends=True) if predicate(line))
    return source.replace(old, update(old), 1)


def transform(source):
    cube, vector = source.split(AIV, 1)
    first = "          %133 = arith.extsi %121 : i32 to i64\n"
    end = "          %138 = hivm.hir.pointer_cast"
    assert cube.count(first) == 1 and cube.count(end) == 1
    begin = cube.index(first)
    finish = cube.index(end, begin)
    second = cube[begin:finish]
    stage_odd = "@flagos_qk_stage_k(%kdeq_descriptor_5, %kdeq_scratch_5, %true)"
    assert second.count(stage_odd) == 1
    second = second.replace(stage_odd, "@flagos_qk_stage_k_odd(%kdeq_descriptor_5, %kdeq_scratch_5, %false)")
    cube = cube[:begin] + cube[finish:]
    # Both L1 writes follow the retained reverse event on the even slot.
    cube = replace_line(cube, lambda line: "@flagos_qk_stage_k(%kdeq_descriptor_4, %kdeq_scratch_4, %true)" in line,
                        lambda line: line + second)
    cube = replace_line(cube, lambda line: "func.call @flagos_qk_deq_k_f16(" in line and "%kdeq_scratch_5)" in line,
                        lambda line: line.replace("@flagos_qk_deq_k_f16(", "@flagos_qk_deq_k_f16_odd("))
    for stem, name in SYMBOLS.items():
        cube = replace_line(cube, lambda line: f"  func.func private @{stem}(" in line,
                            lambda line: line + line.replace(f"@{stem}(", f"@{name}("))
    # E6 is reserved for the odd scale slot. E7 remains on the existing path.
    assert not re.search(r"<EVENT_ID6>|<EVENT_ID7>", cube)
    assert cube.index("@flagos_qk_stage_k_odd(%kdeq_descriptor_5") < cube.index("          %131 =")
    return cube + AIV + vector


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.source.read_bytes()
    assert sha256(raw).hexdigest() == BASE_SHA
    args.output.write_bytes(transform(raw.decode()).encode())
