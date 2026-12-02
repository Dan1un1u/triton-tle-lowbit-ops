"""Replay the steady-state right QK elision for wholly masked causal tail pages."""

from hashlib import sha256
from pathlib import Path
import sys
from textwrap import indent


HIR_SHA = "32d2e5da07e29d6cbe7e91213a14c0c44cb7156ab01cf766bde1f3107344ec60"
VEC_START = "  func.func @token_prefill_carried_mix_aiv("
BUILD_NAME = "c8-tail-score-build-v1"
REPLAY_NAME = "c8-tail-score-replay-v1"
ARM = "tail_score"
BINARY = "tail-score.o"


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def lower(raw):
    assert sha256(raw).hexdigest() == HIR_SHA
    cube, vector = raw.decode().split(VEC_START)
    # Cube %40 is the absolute first query in this 64-query tile. Each
    # K128 right page starts at column 128 within a 256-key page pair.
    assert "%40 = arith.addi %35, %31 : i32" in cube
    assert "%query_in_pair = arith.remsi %39, %c256_i32 : i32" in vector
    assert "%needed_right = arith.ori %is_prefix, %some_right : i1" in vector
    loop = "      %v_final = scf.for"
    definitions = (
        "      %tail_query_start = arith.remsi %40, %c256_i32 : i32\n"
        "      %tail_needs_right = arith.cmpi sgt, %tail_query_start, %c64_i32 : i32\n"
        "      %tail_qk_pair = arith.subi %43, %c1_i32 : i32\n"
    )
    cube = replace(cube, loop, definitions + loop)

    begin = cube.index("          %138 = hivm.hir.pointer_cast(%c229376_i64)")
    end = cube.index("          %141 = arith.cmpi eq, %122, %c0_i32", begin)
    right = cube[begin:end]
    assert all(right.count(f"func.call @{operation}(") == 1 for operation in (
        "flagos_load_shared_c8_key", "mma_tile_int8_t_to_int32_t_tb",
        "flagos_qk_shared_scalar_s8",
    ))
    assert "sync_block" not in right
    # On the elided path the unused MTE1-to-MTE2 event 0 stays pending.
    # Keep the right-page cross-core event for the Vector's zero-P path.
    guard = (
        "          %qk_is_prefix = arith.cmpi ne, %90, %tail_qk_pair : i32\n"
        "          %qk_needs_right = arith.ori %qk_is_prefix, %tail_needs_right : i1\n"
        "          scf.if %qk_needs_right {\n"
    )
    changed = cube[:begin] + guard + indent(right, "  ") + "          }\n" + cube[end:]
    assert changed.count("sync_block_set") == cube.count("sync_block_set")

    for context in (24576, 32768):
        for query_first in range(context - 8192, context, 64):
            offset = query_first % 256
            if offset > 64:
                continue
            assert offset + 63 < 128
            assert all(offset + subblock * 32 < 128 for subblock in (0, 1))
    return (changed + VEC_START + vector).encode()


def build_script(source):
    anchor = '    "$root"/c8-qk-wide-unit-build-*) variant=wide_pair; binary=wide_flag ;;\n'
    source = replace(
        source, anchor, anchor +
        f'    "$root"/{BUILD_NAME}) variant={ARM}; binary={BINARY[:-2]} ;;\n',
    )
    anchor = '            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == pair_key ]]; then'
    return replace(
        source, anchor,
        f'            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == {ARM} ]]; then\n'
        '                python3 /variant/c8_tail_score_experiment.py lower /scalar/shared-s8.mlir "$out.mlir"\n'
        + anchor,
    )


def replay_script(source):
    source = replace(source, "name=c8-qk-wide-unit-replay-v1\n", f"name={REPLAY_NAME}\n")
    source = replace(
        source, 'schedule="$root/c8-qk-wide-unit-build-v1"',
        f'schedule="$root/{BUILD_NAME}"',
    )
    return replace(
        source, "bench_c8_probability_order.py /result/report.json wide_flag wide_late wide_pair",
        "c8_tail_score_experiment.py bench /result/report.json",
    )


def bench(output):
    import bench_c8_probability_order as replay

    replay.CANDIDATES[ARM] = (
        BINARY, "skip the unused right K128 DMA, QK and INT8 Fixpipe on a "
        "fully masked causal tail while keeping both ready notifications",
    )
    replay.main(output, ARM)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "bench":
        bench(Path(args[0]))
    elif command == "check":
        print(sha256(lower(Path(args[0]).read_bytes())).hexdigest())
    else:
        original, output = map(Path, args)
        if command == "lower":
            output.write_bytes(lower(original.read_bytes()))
        else:
            generate = {"build-script": build_script, "replay-script": replay_script}[command]
            output.write_text(generate(original.read_text(encoding="utf-8")), encoding="utf-8")
