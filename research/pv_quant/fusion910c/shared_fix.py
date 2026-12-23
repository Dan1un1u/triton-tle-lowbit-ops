"""Controlled 910C experiment with a common Fixpipe scale and earlier P notification.

Change the binary exponent at the QK handoff, then remove just the redundant
scale writes. Retain the original PV encoding, dequantization factor and
fallback behavior. A second axis moves P-ready ahead of the previous merge.
These objects are replay-only and are never auto-selected for model serving.
"""

import argparse
import json
from pathlib import Path

from panel import paired, digest, report, REPLAY
from upper_mass import BASE, NEW_KERNEL
from variants import CUBE, VEC, change

PREFIX = "wide+" + BASE
CASES = ("limit68", "scale512", "shared512", "early64", "earlyset", "early512")
NAMES = tuple(PREFIX + "+" + k for k in CASES)
PAIRS = (
    ("limit68", "scale512"),
    ("scale512", "shared512"),
    ("limit68", "shared512"),
    ("limit68", "early64"),
    ("early64", "earlyset"),
    ("earlyset", "early512"),
    ("shared512", "early512"),
    ("limit68", "early512"),
)


def constants(cube, vector, *, keep):
    """QK/512 with 8x larger row coefficients. Leave the PV scale at 1/512."""
    assert cube.count("set_quant_pre(ScoreScale);") == 2
    assert cube.count("set_quant_pre(0x3b000000ULL);") == 2
    cube = change(
        cube,
        "constexpr uint64_t ScoreScale = 0x3c800000ULL; // FP32 1/64",
        "constexpr uint64_t ScoreScale = 0x3b000000ULL; // FP32 1/512",
    )
    vector = change(
        vector,
        "constexpr float HandoffFactor = 0.7071067811865475f; // 8 / sqrt(128)",
        "constexpr float HandoffFactor = 5.65685424949238f; // 64 / sqrt(128)",
    )
    if not keep:
        # Each task first sets the score conversion in the QK-only prologue.
        # The tail drain keeps its own setup. Remove the two writes only in
        # the steady-state MIX loop. No changes to waits or tile sizes.
        i = cube.index("_mlir_ciface_flagos_paged_pv_mix(")
        prefix, loop = cube[:i], cube[i:]
        for field in ("ScoreScale", "0x3b000000ULL"):
            loop = change(loop, f"set_quant_pre({field});", "")
        cube = prefix + loop
        assert cube.count("set_quant_pre(") == 2
    return cube, vector


def patch(folder, key, cube, vector):
    import upper_mass
    import release_p

    assert key in CASES[1:]
    vector = upper_mass.patch(vector)
    if key.startswith("early"):
        vector = release_p.patch(folder, vector, "premerge")
    if key != "early64":
        cube, vector = constants(cube, vector, keep=key in ("scale512", "earlyset"))
    return cube, vector


def summarize(folder, tag):
    from release_p import layout

    root = Path((folder / (tag + ".path")).read_text().strip())
    raw = json.loads((root / REPLAY / "report.json").read_bytes())
    result = report(folder, tag, False)
    cfg = raw["config"]
    refs = {info["name"].split("+")[-1]: k for k, info in cfg["variants"].items()}
    assert set(refs) == set(CASES) and refs["limit68"] == "var0"
    assert cfg["variants"]["var0"]["sha"] == NEW_KERNEL
    assert set(result["ranks"]) == {"0", "1"}
    assert result["context"] == 32768 and not result["diagnostic_only"]
    sources = result["kernels"] = {}
    for k in CASES:
        record = cfg["variants"][refs[k]]
        root_ = root.parent / record["root"] / "c8-paged-int8-pv-build-v12"
        pg = root_ / "paged-int8-pv.mlir"
        assert record["sha"] == digest(root_ / "paged-int8-pv.o")
        if k.startswith("early"):
            assert layout(pg.read_text())["early"]
        sources[k] = dict(
            object=record["sha"],
            cube=digest(root_ / "input" / CUBE),
            vector=digest(root_ / "input" / VEC),
            schedule=digest(pg),
        )
    for control, repeat, shared in (CASES[:3], CASES[3:]):
        assert len({sources[v]["schedule"] for v in (control, repeat, shared)}) == 1
        assert sources[repeat]["vector"] == sources[shared]["vector"]
        assert len({sources[v]["cube"] for v in (control, repeat, shared)}) == 3
    for first, second in zip(CASES[:3], CASES[3:]):
        assert sources[first]["cube"] == sources[second]["cube"]
    for rank, summary in result["ranks"].items():
        log = raw["ranks"][rank]
        arms = summary["arms"]
        for case in CASES:
            arm = arms[PREFIX + "+" + case]
            assert arm["binary"] == sources[case]["object"]
            assert set(arm["checks"]) == {"normal", "stress", "boundary"}
            extra = log["limit_near"]
            row = extra[refs[case]]
            arm["checks"]["limit_near"] = dict(
                same_bits_as_first=all(
                    row[k] == extra["var0"][k] for k in ("bits", "mask_bits")
                ),
                output_bits=row["bits"],
                mask_bits=row["mask_bits"],
                rejected=row["rejects"],
                fallback_exact=row["rejection_exact"],
                reference=row["reference"],
                l2=row["error"]["l2"],
            )
            arm["all_identical"] = all(
                v["same_bits_as_first"] and v["fallback_exact"]
                for v in arm["checks"].values()
            )
        summary["paired"] = {
            a + "_to_" + b: {
                f: paired(log[f][refs[a]], log[f][refs[b]]) for f in ("times", "ready")
            }
            for a, b in PAIRS
        }
    result["valid"] = all(
        record["arms"][name]["all_identical"]
        for name in NAMES
        for record in result["ranks"].values()
    )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.dir, args.tag)
    args.save.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("Outputs and rejection masks identical across all cases:", data["valid"])
