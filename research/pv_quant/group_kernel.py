"""Research-only rewrites of the pinned T150 staged Q512 x K128 prefill kernel."""

import importlib.util
import sys
from pathlib import Path

import torch

# Each query row's logical order must be restored after the INT8 MMA row permutation.
PERM = """    codes = tl.reshape(tl.permute(tl.reshape(codes, (32, 4, 4, 128)), (0, 2, 1, 3)), (512, 128))
    bias = tl.load(v_sum_ptr + (safe_page * 2 + kv_head) * 128 + columns)
    initial = tl.broadcast_to(bias[None, :], (512, 128))
    prod = tl.dot(codes, v, initial, out_dtype=tl.int32)
"""
TAIL = """        restored = (rows // 16) * 16 + (rows % 4) * 4 + ((rows // 4) % 4)
        output_row = (first_query + restored // 8) * 16 + group * 8 + restored % 8
        denominator = tl.reshape(tl.permute(tl.reshape(denominator, (32, 4, 4)), (0, 2, 1)), (512,))
        data_row = output_row * SPLITS + split"""


def rewrite(text, name):
    dual = name in ("dual", "two")
    oracle = name in ("dual", "two", "one")
    body = """    peak = tl.maximum(tl.max(weighted, axis=1), 1.0e-30)
"""
    if oracle:
        # row_max is from the untimed peak kernel. Use these only for diagnosis.
        body += """    distance = (row_max.to(tl.int32, bitcast=True) - peak.to(tl.int32, bitcast=True)) >> 23
    shift = tl.maximum(0, tl.minimum(15, distance))
"""
        if name == "two":
            body += """    shift = tl.where(shift >= 4, 4, 0)
"""
        body += """    step = (row_max.to(tl.int32, bitcast=True) - (shift << 23)).to(tl.float32, bitcast=True) * (1.0/255.0)
    norm = tl.fma(weighted, (1.0 / step)[:, None], 12582784.0)
"""
    else:
        body += """    step = ((((peak * (1.0/255.0)).to(tl.int32, bitcast=True) + 8388607) >> 23) << 23).to(tl.float32, bitcast=True)
"""
        if name == "halfbin":
            body += """    step = tl.where(peak <= step * 191.25, step * 0.75, step)
"""
        if name in ("add", "packed", "k64", "rolling") or name.startswith("split"):
            body += """    norm = weighted + (step * 12582784.0)[:, None]
"""
        else:
            body += """    norm = tl.fma(weighted, (1.0 / step)[:, None], 12582784.0)
"""
    body += (
        """    codes = norm.to(tl.int32, bitcast=True).to(tl.int8)
"""
        + PERM
    )
    if oracle:
        body += """    sh = tl.reshape(tl.permute(tl.reshape(shift, (32,4,4)), (0,2,1)), (512,))
"""
        if name == "two":
            body += """    numerator += tl.where(sh[:,None] == 0, prod, 0)
    lower += tl.where(sh[:,None] != 0, prod, 0)
"""
        elif name == "dual":
            body += """    fractional = sh & 7
    rounded = (prod + ((1 << fractional) >> 1)[:,None]) >> fractional[:,None]
    numerator += tl.where(sh[:,None] < 8, rounded, 0)
    lower += tl.where(sh[:,None] >= 8, rounded, 0)
"""
        else:
            body += """    numerator += (prod + ((1 << sh) >> 1)[:,None]) >> sh[:,None]
"""
    else:
        body += """    step_p = tl.reshape(tl.permute(tl.reshape(step, (32,4,4)), (0,2,1)), (512,))
    numerator = tl.fma(prod.to(tl.float32), step_p[:,None], numerator)
"""
    a = text.index("    if PV_INT8:", text.index("def _page_step("))
    b = text.index("    return next_max, next_sum, numerator", a)
    text = text[:a] + body + text[b:]
    text = text.replace("        data_row = output_row * SPLITS + split", TAIL)
    if oracle:
        text = text.replace(
            'maximum = tl.full((BLOCK_Q,), -float("inf"), tl.float32)',
            "maximum = tl.load(maxima + output_row)",
        )
        text = text.replace(
            "numerator = tl.zeros((BLOCK_Q, 128), tl.float32)",
            "numerator = tl.zeros((BLOCK_Q, 128), tl.int32)",
        )
        if dual:
            text = text.replace("row_max, row_sum, numerator,", "row_max, row_sum, numerator, lower,")
            text = text.replace(
                "return next_max, next_sum, numerator", "return next_max, next_sum, numerator, lower"
            )
            text = text.replace(
                "maximum, denominator, numerator, PAGES", "maximum, denominator, numerator, lower, PAGES"
            )
            text = text.replace(
                "maximum, denominator, numerator = _page_step",
                "maximum, denominator, numerator, lower = _page_step",
            )
            text = text.replace(
                "        causal_page =",
                "        lower = tl.zeros((BLOCK_Q, 128), tl.int32)\n        causal_page =",
            )
        merge = "numerator.to(tl.float32)"
        if dual:
            merge += " + lower.to(tl.float32) * " + ("0.0625" if name == "two" else "0.00390625")
        text = text.replace(
            "numerator /= divisor[:, None]",
            f"""acc = {merge}
            step0 = tl.load(maxima + output_row) * (1.0 / 255.0)
            final = acc * (step0 / divisor)[:,None]""",
        ).replace("cols[None, :], numerator)", "cols[None, :], final)")
    if name == "rolling":
        # Track the largest scale seen in this row. Smaller page contributions
        # are right-shifted with ties toward +infinity. No peak prepass.
        a = text.index("    step_p =", text.index("def _page_step("))
        b = text.index("    return next_max, next_sum, numerator", a)
        text = (
            text[:a]
            + """    next_max = tl.maximum(row_max,step)
    cur_exp = next_max.to(tl.int32, bitcast=True) >> 23
    past = tl.minimum(30,cur_exp - (row_max.to(tl.int32, bitcast=True) >> 23))
    gap = tl.minimum(30,cur_exp - (step.to(tl.int32, bitcast=True) >> 23))
    old_shift = tl.reshape(tl.permute(tl.reshape(past,(32,4,4)),(0,2,1)),(512,))
    new_shift = tl.reshape(tl.permute(tl.reshape(gap,(32,4,4)),(0,2,1)),(512,))
    previous = (numerator + ((1 << old_shift) >> 1)[:,None]) >> old_shift[:,None]
    incoming = (prod + ((1 << new_shift) >> 1)[:,None]) >> new_shift[:,None]
    numerator = previous + incoming
"""
            + text[b:]
        )
        text = text.replace(
            'maximum = tl.full((BLOCK_Q,), -float("inf"), tl.float32)',
            "maximum = tl.zeros((BLOCK_Q,), tl.float32)",
        )
        text = text.replace(
            "numerator = tl.zeros((BLOCK_Q, 128), tl.float32)",
            "numerator = tl.zeros((BLOCK_Q, 128), tl.int32)",
        )
        text = text.replace(
            "numerator /= divisor[:, None]",
            """final_scale = tl.reshape(tl.permute(tl.reshape(maximum, (32,4,4)), (0,2,1)), (512,))
            final = numerator.to(tl.float32) * (final_scale / divisor)[:,None]""",
        ).replace("cols[None, :], numerator)", "cols[None, :], final)")
    if name == "packed":
        text = text.replace(
            "prod.to(tl.float32), step_p", "(prod.to(tl.float32,bitcast=True) - 12582912.0), step_p"
        )
    if name == "k64":
        text = text.replace(
            "32, 4, 4, 128)), (0, 2, 1, 3)), (512, 128)", "32, 4, 4, 64)), (0, 2, 1, 3)), (512, 64)"
        )
        text = text.replace("128 + columns)", "128 + tl.arange(0, 128))")
        text = text.replace("and KEY_TILE == 128:", "and KEY_TILE == 64:")
    if name.startswith("split"):
        text = split_features(text, int(name[-1]))
    return text


def split_features(text, parts):
    # Keep one QK/Softmax, emit independent PV dots on contiguous subsets of V channels.
    size = 128 // parts
    acc = ", ".join(f"num{i}" for i in range(parts))
    a = text.index("    if FIXED_SHIFT:\n        v = _load_page_tile")
    b = text.index("    score *=", a)
    text = text[:a] + text[b:]
    a = text.index("    bias = tl.load(v_sum_ptr", text.index("def _page_step("))
    b = text.index("    return next_max, next_sum, numerator", a)
    step = """    step_p = tl.reshape(tl.permute(tl.reshape(step, (32,4,4)), (0,2,1)), (512,))
"""
    for i in range(parts):
        step += f"""    v{i} = _load_page_tile(v_ptr, safe_page * V_STRIDE + kv_head * KEY_TILE * 128 + {size * i * 128}, 0, KEY_TILE, {size}, 1, KEY_TILE, True)
    bias{i} = tl.load(v_sum_ptr + (safe_page * 2 + kv_head) * 128 + {size * i} + tl.arange(0, {size}))
    prod{i} = tl.dot(codes, v{i}, tl.broadcast_to(bias{i}[None,:], (512, {size})), out_dtype=tl.int32)
    num{i} = tl.fma(prod{i}.to(tl.float32), step_p[:, None], num{i})
"""
    text = text[:a] + step + text[b:]
    a = text.index("        numerator = tl.zeros((BLOCK_Q, 128), tl.float32)")
    b = text.index("        # Each query block", a)
    text = (
        text[:a]
        + "".join(f"        num{i} = tl.zeros((BLOCK_Q, {size}), tl.float32)\n" for i in range(parts))
        + text[b:]
    )
    a = text.index("            numerator /= divisor[:, None]")
    b = text.index("    elif CHECK_MODE == 1:", a)
    text = (
        text[:a]
        + "".join(
            f"            tl.store(partial + data_row[:, None]*128 + {i * size} + tl.arange(0,{size})[None,:], num{i} / divisor[:,None])\n"
            for i in range(parts)
        )
        + text[b:]
    )
    a = text.index("def _page_step(")
    b = text.index("@cache\ndef _is_t150", a)
    return text[:a] + text[a:b].replace("numerator", acc) + text[b:]


def build(base, name):
    file = Path("/tmp") / f"group_{name}.py"
    file.write_text(rewrite(Path(base.__file__).read_text(), name))
    spec = importlib.util.spec_from_file_location(file.stem, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def expected_group(name, s, vc, vsc):
    w = s.exp2()
    t = (w * vsc).unflatten(-1, (-1, 64 if name == "k64" else 128))
    peak = t.amax(-1, keepdim=True).clamp_min(1e-30)
    top = peak.amax(-2, keepdim=True)
    denom = w.sum(-1, keepdim=True)
    if name == "rolling":
        power = (peak / 255.0).log2().ceil()
        step = power.exp2()
        prod = (t / step).round().transpose(1, 2) @ vc.unflatten(1, (-1, 128))
        ex = power.transpose(1, 2)
        prev = ex[:, 0]
        acc = prod[:, 0].double()
        for j in range(1, prod.shape[1]):
            cur = torch.maximum(prev, ex[:, j])
            a = (cur - prev).clamp_max(30).double().exp2()
            b = (cur - ex[:, j]).clamp_max(30).double().exp2()
            acc = (acc / a + 0.5).floor() + (prod[:, j].double() / b + 0.5).floor()
            prev = cur
        return acc.float() * prev.exp2() / denom
    if name in ("pow", "add", "packed", "k64", "halfbin") or name.startswith("split"):
        step = (peak / 255.0).log2().ceil().exp2()
        if name == "halfbin":
            step = torch.where(peak <= step * 191.25, step * 0.75, step)
        return ((((t / step).round() * step).flatten(-2)) @ vc) / denom
    sh = ((top / peak).log2().floor()).clamp(0, 15)
    if name == "two":
        sh = (sh >= 4).float() * 4
    codes = (t / (top * torch.exp2(-sh) / 255.0)).round().clamp_max(255)
    dot = codes.transpose(1, 2) @ vc.unflatten(1, (-1, 128))
    sh = sh.transpose(1, 2)
    fract = sh % 8 if name == "dual" else sh
    if name == "two":
        fract = torch.zeros_like(sh)
    align = torch.exp2(fract)
    val = ((dot + (align * 0.5).floor()) / align).floor() * torch.exp2(fract - sh)
    return val.sum(1) * (top.squeeze(-1) / 255.0) / denom
