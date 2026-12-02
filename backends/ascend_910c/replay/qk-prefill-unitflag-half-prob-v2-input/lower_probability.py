"""Keep UnitFlag's Cube code and vary the precision of the Vector weight calculation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

AIV = "  func.func @token_prefill_carried_mix_aiv"
F16 = "tensor<64x128xf16>"
F32 = "tensor<64x128xf32>"
OLD_FIXPIPE = "fixpipe_nz2nd_int32_t_to_half_4d_to_2d"


def lower_hir(source, mode):
    lines = source.splitlines()
    begin = [i for i, line in enumerate(lines) if "hivm.hir.vexp " in line]
    assert len(begin) == 2, begin
    changes = {}
    scale_names = set()
    for site, end in enumerate(begin):
        start = end - 4
        cast, expand, broadcast, mul, exp = lines[start:end + 1]
        score = re.search(r"hivm.hir.vcast ins\((%\w+) : tensor<64x128xf16>\)", cast)
        scale = re.search(r"tensor.expand_shape (%\w+).*tensor<64xf32> into tensor<64x1xf32>", expand)
        output = re.fullmatch(r"(\s*)(%\w+) = hivm.hir.vexp ins\(%\w+ : tensor<64x128xf32>\) "
                              r"outs\((%\w+) : tensor<64x128xf32>\) -> tensor<64x128xf32>", exp)
        assert score and scale and output, (cast, expand, exp)
        assert "hivm.hir.vbrc " in broadcast and "hivm.hir.vmul " in mul
        scale_names.add(scale[1])
        pad, weight, wide_buf = output.groups()
        buf, column, wide, scaled, half_exp = (
            f"%prob_{part}_{site}" for part in ("buf", "col", "bcast", "scaled", "exp")
        )
        steps = [
            f"{pad}{buf} = tensor.empty() : {F16}",
            f"{pad}{column} = tensor.expand_shape %q_scale_half [[0, 1]] output_shape [64, 1] "
            ": tensor<64xf16> into tensor<64x1xf16>",
            f"{pad}{wide} = hivm.hir.vbrc ins({column} : tensor<64x1xf16>) "
            f"outs({buf} : {F16}) broadcast_dims = [1] -> {F16}",
            f"{pad}{scaled} = hivm.hir.vmul ins({score[1]}, {wide} : {F16}, {F16}) "
            f"outs({buf} : {F16}) -> {F16}",
        ]
        if mode == "half_exp":
            steps += [
                f"{pad}{half_exp} = hivm.hir.vexp ins({scaled} : {F16}) outs({buf} : {F16}) -> {F16}",
                f"{pad}{weight} = hivm.hir.vcast ins({half_exp} : {F16}) outs({wide_buf} : {F32}) -> {F32}",
            ]
        else:
            logit = f"%prob_logit32_{site}"
            steps += [
                f"{pad}{logit} = hivm.hir.vcast ins({scaled} : {F16}) outs({wide_buf} : {F32}) -> {F32}",
                f"{pad}{weight} = hivm.hir.vexp ins({logit} : {F32}) outs({wide_buf} : {F32}) -> {F32}",
            ]
        changes[start] = steps

    scale, = scale_names
    scale_at, = (i for i, line in enumerate(lines)
                 if line.lstrip().startswith(scale + " =") and line.endswith("-> tensor<64xf32>"))
    assert scale_at < min(begin)
    indent = lines[scale_at][:-len(lines[scale_at].lstrip())]
    removed = set(j for i in changes for j in range(i + 1, i + 5))
    lowered = []
    for i, line in enumerate(lines):
        if i in changes:
            lowered.extend(changes[i])
        elif i not in removed:
            lowered.append(line)
        if i == scale_at:
            lowered += [
                f"{indent}%q_scale_half_buf = tensor.empty() : tensor<64xf16>",
                f"{indent}%q_scale_half = hivm.hir.vcast ins({scale} : tensor<64xf32>) "
                "outs(%q_scale_half_buf : tensor<64xf16>) -> tensor<64xf16>",
            ]
    return "\n".join(lowered) + "\n"


def snapshot(log):
    text = log.read_text(encoding="utf-8")
    start = re.search(r"(?m)^// -----// IR Dump After ConvertHIVMToStandard .*?\n", text)
    assert start, log
    tail = text[start.end():]
    end = re.search(r"(?m)^}\s*$", tail)
    assert end and re.search(r"(?m)^module attributes", tail[:end.end()]), log
    return tail[:end.end()].rstrip() + "\n"


def vector_declarations(prefix):
    code = []
    symbols = []
    for line in prefix.splitlines(keepends=True):
        is_vector_declaration = (line.startswith("  func.func private @")
                                 and "#hivm.func_core_type<AIV>" in line)
        (symbols if is_vector_declaration else code).append(line)
    return "".join(code), "".join(symbols)


def merge(candidate, standard, unitflag):
    before, after = candidate.replace(OLD_FIXPIPE, "flagos_qk_deq_f16").split(AIV, 1)
    base_cube, _ = standard.split(AIV, 1)
    target_cube, target_aiv = unitflag.split(AIV, 1)
    before, declarations = vector_declarations(before)
    base_cube, _ = vector_declarations(base_cube)
    target_cube, _ = vector_declarations(target_cube)
    if before != base_cube:
        from difflib import unified_diff
        import itertools
        diff = unified_diff(base_cube.splitlines(), before.splitlines(), n=1, lineterm="")
        raise AssertionError("Cube IR changed during Vector lowering:\n" + "\n".join(
            x[:240] for x in itertools.islice(diff, 32)
        ))

    base_head, body = after.split("\n", 1)
    expected_head = target_aiv.split("\n", 1)[0]
    reserved = "memref<?xf32, #hivm.address_space<gm>>"
    dead = f"%arg7: {reserved} {{tt.divisibility = 16 : i32}}"
    live = f"%arg7: {reserved} {{tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}}"
    assert dead in base_head and re.search(r"%arg7\b", body) is None
    assert base_head.replace(dead, live) == expected_head
    return target_cube + declarations + AIV + expected_head + "\n" + body


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("hir", "merge"))
    p.add_argument("mode", choices=("half_mul", "half_exp"))
    args = p.parse_args()
    out = Path("/result")
    early = Path("/early")
    if args.phase == "hir":
        result = lower_hir((early / "narrow_hir.mlir").read_text(encoding="utf-8"), args.mode)
        (out / f"{args.mode}_hir.mlir").write_text(result, encoding="utf-8")
        return
    target = Path("/unit/unitflag.mlir").read_text(encoding="utf-8")
    candidate = snapshot(out / f"{args.mode}_hir.log")
    linked = merge(candidate, (early / "narrow_linked.mlir").read_text(encoding="utf-8"), target)
    (out / f"{args.mode}.mlir").write_text(linked, encoding="utf-8")
    row = {"arm": args.mode,
           "mixed_cube_ir_sha256": sha256(vector_declarations(linked.split(AIV, 1)[0])[0].encode()).hexdigest(),
           "mixed_ir_sha256": sha256(linked.encode()).hexdigest(),
           "base_unitflag_ir_sha256": sha256(target.encode()).hexdigest(),
           "base_cube_ir_sha256": sha256(vector_declarations(target.split(AIV, 1)[0])[0].encode()).hexdigest()}
    assert row["mixed_cube_ir_sha256"] == row["base_cube_ir_sha256"]
    (out / f"{args.mode}_ir.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print("FLAGOS_HALF_PROB_LOWERED", args.mode, row, flush=True)


if __name__ == "__main__":
    main()
