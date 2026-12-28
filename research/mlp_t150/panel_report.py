"""Recalculate per-rank checks without a device, preserving rejected cases."""

import argparse
import json
from pathlib import Path


def analyze(rows):
    assert len(rows) == 2
    for i, t in enumerate(rows):
        assert t["rank"] == i and t["replays"] == 127
        assert [(x["chunk"], x["layer"]) for x in t["pre"]] == [
            divmod(j, 48) for j in range(192)
        ]
        assert [{k: x[k] for k in ("layer", "n")} for x in t["decode"]] == [
            dict(layer=j, n=127) for j in range(48)
        ]
    pre = rows[0]["pre"] + rows[1]["pre"]
    dec = rows[0]["decode"] + rows[1]["decode"]
    assert all(x["rows"] == 65536 for x in pre)
    routing = {
        k: sum(x["routing"][k] for x in pre + dec)
        for k in ("frozen_ids", "frozen_weight_bytes", "torch_ids")
    }
    routing["worst_weights_l2"] = max(
        x["routing"]["torch_weights_l2"] for x in pre + dec
    )
    routing["logit_diff_bytes"] = sum(x["logits_bytes"] for x in dec)
    assert (
        routing["frozen_ids"]
        == routing["frozen_weight_bytes"]
        == routing["logit_diff_bytes"]
        == 0
    )
    result = dict(
        prefill_rows=65536 * len(pre), decode_rows=127 * 8 * len(dec), routing=routing
    )
    result["prefill"] = {
        "max_layer_l2": {
            k: max(x["relative_l2"][k] for x in pre) for k in pre[0]["relative_l2"]
        },
        "worst_expert": {
            k: max(x["worst_expert"][k]["relative_l2"] for x in pre)
            for k in pre[0]["worst_expert"]
        },
        "candidate_minus_frozen_bytes": {
            k: sum(x["diff_bytes"][k] for x in pre) for k in pre[0]["diff_bytes"]
        },
        "candidate_minus_torch_values": {
            k: sum(x["mismatch"][k] for x in pre) for k in pre[0]["mismatch"]
        },
    }
    result["decode"] = {
        k: dict(
            max_layer_l2=max(x["checks"][k]["l2"] for x in dec),
            worst_item=max(x["checks"][k]["worst"] for x in dec),
            candidate_minus_frozen_bytes=sum(x["checks"][k]["diff_bytes"] for x in dec),
        )
        for k in dec[0]["checks"]
    }
    result["prefill"]["implementation_pass"] = all(x["pass_all"] for x in pre)
    ns = sum(x.get("sequence", False) for x in pre)
    if ns:
        assert ns == len(pre), "use separate reports for mixed partitioning"
        assert not result["prefill"].pop("candidate_minus_frozen_bytes")
        result["sequence"] = {
            "blocks_by_rank": ns // 2,
            "logical_routes_total": sum(x["logical_routes"] for x in pre),
            "width": 384,
            "two_partitions": True,
        }
    result["decode_pass"] = all(
        v["worst_item"] < 0.01 and v["max_layer_l2"] < 0.01
        for v in result["decode"].values()
    )
    if "packet" in dec[0]:
        assert all("packet" in d for d in dec)
        p = [d["packet"] for d in dec]
        proto = result["packet"] = {
            key: sum(v[key] for v in p)
            for key in ("rank_diff", "local_bytes", "same_bytes", "vendor_bytes")
        }
        proto.update(
            {key: max(v[key] for v in p) for key in ("worst", "ref_l2", "vendor_l2")}
        )
        proto["observations"] = sum(d["n"] for d in dec)
        proto["arithmetic"] = p[0].get("arithmetic", "separate-product-and-sum")
        if "local_separate_bytes" in p[0]:
            assert all(x["arithmetic"] == proto["arithmetic"] for x in p)
            for key in (
                "local_separate_bytes",
                "tp_separate_bytes",
                "cpu_separate_bytes",
            ):
                proto[key] = sum(x[key] for x in p)
        proto["pass"] = (
            not (proto["rank_diff"] or proto["same_bytes"] or proto["local_bytes"])
            and max(proto["worst"], proto["ref_l2"], proto["vendor_l2"]) < 0.01
        )
        result["decode_pass"] = result["decode_pass"] and proto["pass"]
    if "tp" in pre[0]:
        shared = ("frozen", "torch_local", "torch_chain")
        if "uncompressed_candidate" in pre[0]["tp"]:
            shared += ("uncompressed_candidate",)
        for a, b in zip(*[x["pre"] for x in rows]):
            for k in shared:
                assert a["tp"][k]["changed"] == b["tp"][k]["changed"]
                assert abs(a["tp"][k]["l2"] - b["tp"][k]["l2"]) < 1e-7
        assert not any(x["tp"]["tp_nonidentical"] for x in pre)
        stats = {}
        for key in shared:

            def pair(x):
                return (
                    x["tp"][key]["worst"],
                    x["chunk"],
                    x["layer"],
                    x["tp"][key]["row"],
                )

            stats[key] = dict(
                max_layer_l2=max(x["tp"][key]["l2"] for x in pre),
                mean_layer_l2=sum(x["tp"][key]["l2"] for x in pre) / len(pre),
                worst_token_chunk_layer_row=max(map(pair, pre)),
                changed_one_rank=sum(x["tp"][key]["changed"] for x in rows[0]["pre"]),
                blocks_at_or_above_1pct=sum(
                    x["tp"][key]["worst"] >= 0.01 for x in rows[0]["pre"]
                ),
            )
        stats["unequal_rank_outputs"] = sum(x["tp"]["tp_nonidentical"] for x in pre)
        stats["saturated_peaks"] = sum(sum(x["tp"].get("clipped", [])) for x in pre)
        result["tp"] = stats
        result["strict_screen"] = (
            result["prefill"]["implementation_pass"]
            and result["decode_pass"]
            and not stats["saturated_peaks"]
            and all(
                stats[j]["max_layer_l2"] < 0.01
                and not stats[j]["blocks_at_or_above_1pct"]
                for j in shared
            )
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", nargs="+")
    cli.add_argument(
        "--directory", type=Path, default=Path(__file__).parent / "evidence"
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    report = {}
    for p in args.prefix:
        r = report[p] = analyze(
            [json.loads((args.directory / f"{p}{i}.json").read_bytes()) for i in [0, 1]]
        )
        print(
            p,
            r.get("strict_screen", r["decode_pass"]),
            r.get("tp", {}).get("frozen", {}).get("worst_token_chunk_layer_row"),
        )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
