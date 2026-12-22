"""Paired stripe placement, preserving the four reduction inputs and their order.

The two score windows overlap in their middle two stripes. Reserve five gaps
in the staging area of a dead query (a one-time read). Never extend the
192 KiB UB, the logical page, the DMA's GM shape or the Cube's score layout.
The zero-byte arm controls for splitting the exponent and INT8 cast.
"""

import re
from variants import change, VEC, CUBE, HEAD

BASE = "wide+r7+den+center+native+prefix"
GAPS = (0, 32, 64, 96, 128, 192)
NAMES = tuple(f"pad{g}" for g in GAPS)


def spans(gap):
    assert gap in GAPS
    width = 16384
    return [(i * (width + gap), i * (width + gap) + width) for i in range(6)]


def build(x, gap):
    last = spans(gap)[-1][1]
    assert last <= 98304 + 1024
    middle = spans(gap)[2][0]
    upper = spans(gap)[4][0]
    assert "PV_NO_PHASE 1" not in x
    assert x.count("vmadd(x + ") == 32
    x = change(x, "constexpr int X16 = 32768;", f"constexpr int X16 = {middle};")
    x = change(
        x,
        "constexpr int Tmp16 = X16 + 65536;",
        f"""// Gap {gap} B. Restore constants occupy the dead second KiB of the query.
#ifdef FLAGOS_PAGED_TIMING
#error This UB layout reserves no local clock buffer
#endif
constexpr int Tmp16 = 98304 + 1024;
static_assert(Tmp16 >= {last});""",
    )
    x = change(
        x,
        "constexpr int QueryStage = Tmp16 + 3072;",
        """constexpr int QueryStage = 98304 + 3072;
static_assert(Tmp16 + 3072 <= QueryStage + 1024);
static_assert(Tmp16 + 256 <= QueryStage);""",
    )
    x = change(
        x,
        "copy_gm_to_ubuf(scratch<float>(QueryStage),",
        "copy_gm_to_ubuf(scratch<float>(QueryStage + 1024),",
    )
    x = change(
        x,
        "auto *restore = scratch<float>(QueryStage);",
        "auto *restore = scratch<float>(QueryStage + 1024);",
    )
    x = change(x, "upper ? 65536 :", f"upper ? {upper} :", 2)
    x = change(x, "0, 2, 512, 512, 0);", f"0, 2, 512, 512, {gap // 32});", 2)
    x = change(
        x,
        "dst + sub * 8192, x, 0, 4, 512, 0, 512);",
        f"dst + sub * 8192, x, 0, 4, 512, {gap // 32}, 512);",
    )
    stride = 8192 + gap // 2
    x = change(x, "x + i * 8192", f"x + i * {stride}", 6)
    x = change(x, "x + (i % 4) * 8192", f"x + (i % 4) * {stride}")

    # Convert only live code. The compile-time assertion in encode_rows
    # rejects alternate maximum/sum formats or a different tile size.
    def at(m):
        idx = int(m.group(1))
        return "x + " + str(idx + idx // 8192 * (gap // 2))

    x, n = re.subn(r"(?<=vmadd\()x \+ ([0-9]+)", at, x)
    assert n == 32
    x, n = re.subn(
        r"(?m)^\s*(?:vmax|vadd)\([ab], x[^;\n]+;",
        lambda m: re.sub(r"x \+ ([0-9]+)", at, m[0]),
        x,
    )
    assert n == 4
    x = change(
        x,
        "    vexp(x, x, 128, 1, 1, 8, 8);\n    vexp(x + 16384, x + 16384, 128, 1, 1, 8, 8);",
        "\n".join(
            f"    vexp(x + {j * stride}, x + {j * stride}, 64, 1, 1, 8, 8);"
            for j in range(4)
        ),
    )
    x = change(
        x,
        "        vconv_f162s8r(codes, x, 128, 1, 1, 4, 8);\n        vconv_f162s8r(codes + 16384, x + 16384, 128, 1, 1, 4, 8);",
        "\n".join(
            f"        vconv_f162s8r(codes + {j * 8192}, x + {j * stride}, 64, 1, 1, 4, 8);"
            for j in range(4)
        ),
    )
    return x


def compare(directory, tag):
    import json
    from panel import digest, paired, report, REPLAY

    from pathlib import Path

    path = Path((directory / (tag + ".path")).read_text().strip())
    raw = json.loads((path / REPLAY / "report.json").read_bytes())
    out = report(directory, tag, False)
    programs = raw["config"]["variants"]
    keys = {v["name"]: k for k, v in programs.items()}
    assert set(keys) == {BASE, *(BASE + "+" + n for n in NAMES)}
    builds = {
        name: path.parent / programs[k]["root"] / "c8-paged-int8-pv-build-v12"
        for name, k in keys.items()
    }
    for f in ("input/" + CUBE, "input/" + HEAD, "paged-int8-pv.mlir"):
        hashes = {digest(place / f) for place in builds.values()}
        assert len(hashes) == 1
        out.setdefault("constant", {})[f.split("/")[-1]] = next(iter(hashes))
    vec = (builds[BASE] / "input" / VEC).read_text()
    for g, n in zip(GAPS, NAMES):
        key = BASE + "+" + n
        src = builds[key] / "input" / VEC
        assert src.read_text() == build(vec, g)
        for r in ["0", "1"]:
            item = out["ranks"][r]["arms"][key]
            item["vector_source"] = digest(src)
            assert set(item["checks"]) == {"normal", "boundary", "stress"}
            for c in item["checks"].values():
                assert c["same_bits_as_first"] and c["fallback_exact"]
            for label, control in (("base", BASE), ("pad0", BASE + "+pad0")):
                for what in ("times", "ready"):
                    rows = raw["ranks"][r][what]
                    item.setdefault("vs_" + label, {})[what] = paired(
                        rows[keys[control]], rows[keys[key]]
                    )
    return out


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save", required=True, type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Use assertions")
    args.save.write_text(
        json.dumps(compare(args.dir, args.tag), indent=2, allow_nan=False) + "\n"
    )
