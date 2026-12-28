"""Verify locked token-sharded studies and additional controls from preserved evidence."""

import argparse
import json
from pathlib import Path
from statistics import mean
from analysis import load, assemble
from robustness import board_info, check_compiled, cluster, PREFILL, DECODE
from tp_modes import COLUMNS, COLUMN_KERNELS
from tp_modes import PROTECTED, LINE, LINE_KERNELS, WIRE, weight_budget, PARTIAL
from tp_modes import PLAIN, DEFERRED, PUSH, PIPE, WAVE, OWNER, OWNER_KERNELS

HERE = Path(__file__).resolve().parent
S48 = "3a6747ed5759479ac3e738a49d7143ce67499ef7"
SETS = {"rep": 384, "hold": 64, "retr": 288, "qa": 704}


def symbols(codec):
    if codec in COLUMNS:
        return (PREFILL - {"_down_store", "_shrink", "_combine"}) | set(COLUMN_KERNELS)
    if codec == "e2g32":
        return set(PREFILL)
    keys = PREFILL - {"_twin_gate", "_down_store", "_shrink", "_combine"}
    keys |= {"_two_halves", "_pair_reduce"}
    keys.add("_joint_down" if codec in DEFERRED else "_pair_down")
    if codec not in PLAIN:
        keys.add("_inflate")
    if codec in PUSH:
        keys -= {"_pair_reduce", "_inflate"}
        keys |= {"_send", "_inflate_one"}
    if codec in PIPE:
        keys -= {"_joint_down", "_send"}
        keys |= (
            {"_piece", "_wave", "_flush"}
            if codec in WAVE
            else {"_piece", "_weave", "_drain"}
        )
    if codec in WIRE:
        keys -= {"_inflate_one", "_weave", "_drain"}
        keys |= {"_overlap", "_last", "_read_plain"}
    if codec in PROTECTED:
        keys.add("_guard384")
    if codec in LINE:
        keys -= {"_wave", "_flush", "_inflate_one"}
        keys.update(LINE_KERNELS)
    if codec in OWNER:
        keys -= {"_two_halves", "_fanout"}
        keys.update(OWNER_KERNELS)
    return keys


def arm_checks(rows, method):
    clocks = []
    free = []
    traces = []
    for r in rows:
        arm = r["arms"][method]
        assert arm["natural"] and arm["graph"] == "FULL_DECODE_ONLY"
        assert arm["mlp"]["tp_codec"] == method
        clocks.append(
            dict(
                shard=r["manifest"]["shard"],
                devices=r["manifest"]["devices"],
                summary=board_info(r),
            )
        )
        if method in COLUMNS:
            assert "sequence" not in arm
            assert not any(
                x.endswith(("/seq_path.py", "/owner_split.py"))
                for x in arm["mlp"]["sources"]
            )
            for rank in ("0", "1"):
                launches = arm["dispatch"][rank]["jit"]
                for key, expected in (
                    ("_twin_gate", 192),
                    ("_tp_first", 192),
                    ("_tp_step", 384),
                ):
                    assert (
                        sum(
                            op["first_warmup"]
                            for op in launches
                            if op["name"] == key and op["int8_mma"]
                        )
                        == expected
                    )
                traces.append(arm["replays_by_rank"][rank])
            continue
        for rank in ("0", "1"):
            mem = arm["sequence"][rank]
            assert mem["layers"] == 48 and not mem["streamed_for_audit"]
            assert mem["weight_bytes"] == mem["prepared_bytes"] == weight_budget(method)
            assert mem["rank"] == int(rank) and mem["free"] > 256 * 1024**2
            if method in PARTIAL:
                assert not mem["full_shape_for_diagnostics"]
                assert mem["calibration"] == "first_warmup_chunk"
                assert len(mem["peer_gate_experts"]) == 48
                assert (
                    mem["peer_gate_experts"]
                    == arm["sequence"]["0"]["peer_gate_experts"]
                )
            if method in PROTECTED:
                assert len(mem["down_scale_peaks"]) == 48 and all(
                    0 <= a <= 1 / 32 for a in mem["down_scale_peaks"]
                )
            if method in DEFERRED:
                assert mem["equal_weight_scale_layers"] == list(range(48))
            free.append(mem["free"])
            for k in arm["dispatch"][rank]["jit"]:
                if k["name"] in (
                    "_two_halves",
                    "_owner_gate",
                    "_overlap",
                    "_pair_down",
                    "_joint_down",
                    "_piece",
                    "_weave",
                    "_wave",
                    "_strip_tx",
                ):
                    assert k["int8_mma"] and k["first_warmup"] == 192
            traces.append(arm["replays_by_rank"][rank])
    return dict(
        min_free=min(free, default=None),
        max_free=max(free, default=None),
        timed_replays_each_rank=sum(traces) // 2,
        clocks=clocks,
    )


def compare(cols, method):
    rows = cols[method]

    def diff(a, b):
        return (sum(x["correct"] for x in a) - sum(x["correct"] for x in b)) / len(a)

    out = {}
    for name, peer in cols.items():
        if name == method:
            continue
        out[name] = dict(
            speed=mean(r["wall_s"] for r in peer) / mean(r["wall_s"] for r in rows),
            delta_em=diff(rows, peer),
            equal_output=sum(
                a["output_hash"] == b["output_hash"] for a, b in zip(rows, peer)
            ),
            verdict_changed=sum(
                a["correct"] != b["correct"] for a, b in zip(rows, peer)
            ),
        )
    return out


def validate(
    folder,
    cohorts,
    method="seq48",
    prefix="s",
    lock=S48,
    git=False,
    isolated=False,
    standalone=False,
    against=(),
):
    rows = []
    ids = set()
    output = dict(head=lock, method=method, sets={})
    for cohort in cohorts:
        suffix = cohort + str(SETS[cohort])
        current = load(folder / (prefix + suffix + ".json"))
        studies = (
            []
            if standalone
            else [load(folder / (s + suffix + ".json")) for s in ("", "safe")]
        )
        for before in against:
            assert before != prefix and before.replace("_", "").isalnum()
            studies.append(load(folder / (before + suffix + ".json")))
        if isolated:
            studies.append(load(folder / ("isolated" + suffix + ".json")))
        dims, cols = assemble(studies + [current], cohort != "rep")
        new = {x["input_hash"] for x in cols[method]}
        assert len(new) == SETS[cohort] and new.isdisjoint(ids)
        if cohort == "qa":
            prior = {
                t["input_hash"]
                for f in ("rep384", "hold64", "retr288")
                for rec in load(folder / (f + ".json"))
                for t in rec["rows"]["block"]
            }
            assert len(prior) == 736 and new.isdisjoint(prior)
        ids.update(new)
        rows.extend(current)
        stats = arm_checks(current, method)
        stats["properties"] = compare(cols, method)
        if isolated:
            stats["isolated_repeat"] = compare(cols, "native_sep")
        if len(current) == 6:
            stats["board_bootstrap"] = cluster(
                dims, cols, method, [k for k in cols if k != method]
            )
        output["sets"][cohort] = stats
    output["unique_inputs"] = len(ids)
    assert method.startswith("seq48") or method in COLUMNS
    compiled = check_compiled(rows, method, git, lock, method, symbols(method))
    assert set(compiled["binary_hashes"]) == symbols(method) | DECODE
    output["compiled"] = compiled
    return output


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=HERE / "evidence")
    p.add_argument(
        "--cohorts", nargs="+", choices=list(SETS), default=["rep", "hold", "retr"]
    )
    p.add_argument("--method", default="seq48")
    p.add_argument("--lock", default=S48)
    p.add_argument("--prefix", default="s")
    p.add_argument("--git", action="store_true")
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--standalone", action="store_true")
    p.add_argument(
        "--against",
        action="append",
        default=[],
        help="additional disjoint arm prefix using the identical input sequence and hardware",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = validate(
        a.dir,
        a.cohorts,
        a.method,
        a.prefix,
        a.lock,
        a.git,
        a.isolated,
        a.standalone,
        a.against,
    )
    a.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(
        "unique", out["unique_inputs"], "manifests", out["compiled"]["rank_manifests"]
    )
    for key, x in out["sets"].items():
        print(
            key,
            "min free",
            x["min_free"],
            "replays",
            x["timed_replays_each_rank"],
            "BF16",
            x.get("board_bootstrap", {}).get("bf16", {}).get("wall_s"),
        )
