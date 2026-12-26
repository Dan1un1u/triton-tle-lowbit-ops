"""Audit extra *non-scoring* BF16 replays. Never write question or activation content."""

import argparse
import json
import math
from pathlib import Path

import numerics
import reserve
from receipt import origin, read, sha
from risk import first_layers


def check(captures, output, prefix, variant, all_chunks=False, confirmation=False):
    keys = numerics.ALL if all_chunks else numerics.CHUNKS
    unused, protected = [], []

    def selected(n):
        return range(48) if n == 8192 else reserve.LAYERS

    assert __debug__
    all_rows, receipts, identity = [], {}, set()
    questions = reserve.CONFIRM if confirmation else reserve.QUESTIONS
    for name in reserve.CONFIRM_NAMES if confirmation else reserve.NAMES:
        inp = captures / name
        meta = read(inp / "inputs.json")
        assert meta["complete"] and meta["counts"] == {"kv": 192, "q": 192}
        assert meta["chunk"] == 8192 and meta["graph_mode"] == "FULL_DECODE_ONLY"
        assert meta["output_tokens"] == 128 and meta["input_tokens"] == 32768
        assert meta["dispatch"]["visible_devices"] == 1
        assert "variant" not in meta and meta["saved_layers"] == list(reserve.LAYERS)
        if name.startswith("squad"):
            assert meta["input_hash"] == questions[int(name[5:])]
        audit = meta["diagnostic_only"]["audit"]
        assert not audit.get("pv") and audit["graph_replays"] == 127 and audit["frozen_output_steps"] == 128
        assert [k for k in audit["scheduled_items"] if k > 1] == [8192] * 4
        assert bool(meta.get("all_chunks")) == all_chunks
        if all_chunks:
            assert meta["first_layers"] == list(range(48))
        for stem, start in (("q", 1 if all_chunks else 2), ("kv", 1)):
            expected = {f"{stem}-{c}-{l}.pt" for c in range(start, 5) for l in selected(8192 * c)}
            assert {x.name for x in inp.glob(stem + "-*.pt")} == expected
        folder = output / (prefix + name)
        m = origin(folder)
        argv = read(folder / "run.json")["args"]
        assert Path(argv[argv.index("--inputs") + 1]).resolve() == inp.resolve()
        d = read(folder / "op.json")
        assert d["verified"] and d["args"]["verify"] and d["args"]["no_timing"]
        assert d["args"]["tail"] == 256 and variant in d["args"]["variants"]
        assert sha(folder / "pv_wave.so") == d["binary"]
        assert sha(folder / "pv_stage.py") == d["stage"]
        identity.add((d["binary"], d["stage"], m["pci"], m["image"]))
        rows = []
        seen = set()
        for t in d["tests"]:
            assert t["tail"] == 256 and t["dtype"] == "bf16"
            assert t["cache"] == {"q": [0, 0], "k": [0, 0], "v": [0, 0]}
            record = t["accuracy"][str(variant)]
            point = t["keys"], t["layer"]
            assert point not in seen and point[0] in keys and point[1] in selected(point[0])
            seen.add(point)
            assert record["elements"] == numerics.N and record["full_matches_ready"]
            assert record["missing_waves"] == 8192 and record["rescued_waves"] in range(8193)
            assert all(
                math.isfinite(record[k]) and 0 <= record[k] < 0.01 for k in ("same_l2", "missing_l2")
            )
            deployed = point[0] != 8192 or point[1] in first_layers(variant)
            if not deployed:
                assert 0 <= t["frozen124_l2"] < 0.01
                protected.append(t["frozen124_l2"])
            (rows if deployed else unused).append(
                dict(request=name, keys=point[0], layer=point[1], **record)
            )
        assert seen == {(k, l) for k in keys for l in selected(k)}
        all_rows.extend(rows)
        receipts[name] = dict(
            capture=sha(inp / "inputs.json"),
            input_hash=meta["input_hash"],
            capture_bus=meta["dispatch"]["pci_bus_id"],
            op=sha(folder / "op.json"),
            **numerics.dist(rows),
        )
    assert len({s["input_hash"] for s in receipts.values()}) == len(receipts)
    ((binary, stage, pci, image),) = identity
    return dict(
        variant=variant,
        binary=binary,
        stage=stage,
        pci=pci,
        image=image,
        score=False,
        by_request=receipts,
        all=numerics.dist(all_rows),
        **(
            dict(
                excluded_first_alternatives=numerics.dist(unused),
                frozen124_count=len(protected),
                frozen124_max_l2=max(protected),
            )
            if unused
            else {}
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", default="challenge-")
    parser.add_argument("--variant", required=True, type=int)
    parser.add_argument("--all-chunks", action="store_true")
    parser.add_argument("--confirmation", action="store_true")
    a = parser.parse_args()
    result = check(a.captures, a.out.parent, a.prefix, a.variant, a.all_chunks, a.confirmation)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["all"]["count"], {k: r["maximum"] for k, r in result["all"]["metrics"].items()})
