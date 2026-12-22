"""A/B the cross-core P notification, preserving all three storage slots.

Only for the isolated FP16-score, direct-rounding graph. In every version the
old result is in UB before the P DMA can run, preventing overwrite by the new
PV on the same slot. The two controls split the functions identically, then
issue the original notification at the end.
"""

from variants import change
from wide_issue import early_p, tidy

CASES = ("postsum", "presum", "postmerge", "premerge")

# 64 rows per AIV. The live registers at the split are all in UB. Recreate
# pointers, not the data; neither the other AIV nor the Cube shares this UB.
LOCAL = """    const bool upper = ((absolute_start / Keys - band) & 1) == 0;
"""
MORE = """    auto *x = scratch<__fp16>(upper ? X16 : InputU8);
    auto *rs = scratch<__fp16>(Tmp16) + 1152;
    auto *m32 = scratch<float>(Tmp16 + 2496);
    auto *factor = m32 + 64;
    auto *mass = scratch<float>(Mass);
    set_vector_mask(Mask, Mask);
"""
NEXT = '        + call("page_tail", "%scratch", "%phase", "%head_pair", "%site", "%band", "%tile", "%sub", "%absolute")'
NOTIFY = '        + synchronization("p", 8, 11, sending=True)'


def source_split(x, before_sum):
    if before_sum:
        # Allocate codes in PvHalf, then sum in-place in the FP16 X buffer.
        # On the first/current page wait for the floating DMA before reusing it.
        x = early_p(tidy(x))
    assert "static_assert(VectorRows == 64 && Keys == 512 && Elements == 8192);" in x
    assert "scratch<float>(Tmp16 + 2496)" in x
    assert "auto *rs = tmp + 1152;" in x
    assert "auto *factor = weights + 64;" in x
    assert "group, absolute_start, probe, trace);" in x
    assert x.count("vconv_f162s8r(codes") == 2

    # Protect the old PV slot even if Cube catches up while Vector is summing.
    old = "        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);"
    x = change(x, old, "")
    mark = "    if (edge) {\n        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);"
    x = change(x, mark, "    if (band >= 3)\n" + old + "\n" + mark)
    body = ""
    if before_sum:
        a = x.index("    tick(8);", x.index("    tick(7);"))
        b = x.index("\n}\n} // namespace", a)
        body = x[a:b]
        assert "vadd(x, x, x+8192," in body and "vmla(mass, m32, factor," in body
        assert "copy_" not in body and "wait_flag" not in body
        x = x[:a] + x[b:]
    at = x.index("    tick(13);")
    begin = x.index(
        'extern "C" [aicore] __attribute__((always_inline)) void _mlir_ciface_flagos_paged_pv_probability('
    )
    head = x[begin : x.index("{", begin) + 1].replace(
        "_pv_probability(", "_pv_page_tail("
    )
    return (
        x[:at]
        + "}\n\n"
        + head
        + "\n"
        + LOCAL
        + (MORE + body + "\n" if before_sum else "")
        + x[at:]
    )


def patch(folder, x, case):
    assert case in CASES
    lower = folder / "lower_c8_paged_int8_pv.py"
    text = lower.read_text()
    a = text.index('    "probability": (')
    b = text.index('    "add": (', a)
    block = text[a:b]
    text = change(text, block, block + block.replace('"probability"', '"page_tail"'))
    seq = [NOTIFY, NEXT] if case.startswith("pre") else [NEXT, NOTIFY]
    text = change(text, NOTIFY, "\n".join(seq))
    compile(text, str(lower), "exec")
    code = source_split(x, case.endswith("sum"))
    lower.write_text(text)
    return code


def layout(raw):
    """Locate all three ring notifications in the generated vector loop."""
    import re

    def unique(token):
        assert raw.count(token) == 1, token
        return raw.index(token)

    start = unique("func.call @flagos_paged_pv_probability(")
    tail = unique("func.call @flagos_paged_pv_page_tail(")
    sends = [
        m.start()
        for m in re.finditer(
            r"(?m)sync_block_set\[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>\] flag = %event_(?:7|8|11) ",
            raw,
        )
    ]
    assert start < tail and len(sends) == 3 and min(sends) > start
    assert max(sends) < tail or tail < min(sends)
    return dict(sends=len(sends), early=tail > max(sends))


def audit(dir_, tag):
    from pathlib import Path
    import json
    from panel import report, REPLAY, paired, digest
    from variants import VEC, CUBE

    base = "wide+r7+den+center+native+prefix"
    result = report(dir_, tag, False)
    assert set(result["ranks"]) == {"0", "1"}
    path = Path((dir_ / (tag + ".path")).read_text().strip())
    trace = json.loads((path / REPLAY / "report.json").read_bytes())
    variants = trace["config"]["variants"]
    refs = {v["name"]: k for k, v in variants.items()}
    assert set(refs) == {base, *(base + "+" + case for case in CASES)}

    def build(name):
        return path.parent / variants[refs[name]]["root"] / "c8-paged-int8-pv-build-v12"

    version = digest(build(base) / "input" / CUBE)
    for name in CASES:
        folder = build(base + "+" + name)
        vec = digest(folder / "input" / VEC)
        source = folder / "paged-int8-pv.mlir"
        scheme = layout(source.read_text())
        assert scheme["early"] == name.startswith("pre")
        assert digest(folder / "input" / CUBE) == version
        result.setdefault("schedule", {})[name] = dict(
            **scheme, mlir=digest(source), vector=vec, cube=version
        )
        if scheme["early"]:
            compare = build(base + "+post" + name[3:])
            assert digest(compare / "input" / VEC) == vec
    for r, z in result["ranks"].items():
        for name in CASES:
            key = base + "+" + name
            stat = z["arms"][key]
            assert set(stat["checks"]) == {"normal", "stress", "boundary"}
            for c in stat["checks"].values():
                assert c["same_bits_as_first"] and c["fallback_exact"]
            for k in ("times", "ready"):
                raw = trace["ranks"][r][k]
                stat.setdefault("versus_unsplit", {})[k] = paired(
                    raw[refs[base]], raw[refs[key]]
                )
                if name.startswith("pre"):
                    post = refs[base + "+post" + name[3:]]
                    stat.setdefault("versus_post", {})[k] = paired(
                        raw[post], raw[refs[key]]
                    )
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import json

    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    args.save.write_text(
        json.dumps(audit(args.dir, args.tag), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
