"""Same-board cost of replacing two copies of expert weights with column stripes.

This report keeps three measurements separate: timed telemetry from the primary
panel, isolated allocator diagnostics, and the immutable weight tensor sizes.
"""

import argparse
import json
import statistics
from hashlib import sha256
from pathlib import Path

from analysis import assemble, load
from robustness import cluster, check_compiled
from seq_audit import symbols
from tp_modes import weight_budget

GIB = 2**30
C, W = "cols3", "seq48wide"
MEMBERS = ("bf16", "native", "block", W, C)


def board_peaks(studies):
    """A maximum over samples on each individual die, not the mean of maxima."""
    peaks = {name: {} for name in MEMBERS}
    count = {name: 0 for name in MEMBERS}
    for shards in studies:
        for shard in shards:
            spec = shard["manifest"]
            for name, arm in shard["arms"].items():
                if name not in peaks:
                    continue
                tele = arm["telemetry"]
                points = [
                    p for p in tele["points"] if 0 < p["completed"] < spec["samples"]
                ]
                assert points and tele["interval"] == 8 and not tele["sensor_errors"]
                count[name] += len(points)
                for device in spec["devices"].split(","):
                    values = [p["devices"][device]["memory.used"] for p in points]
                    assert min(values) > 0 and device not in peaks[name]
                    peaks[name][device] = max(values) / 1024
    assert all(
        len(peaks[name]) == 12 and peaks[name].keys() == peaks[C].keys()
        for name in MEMBERS
    )
    out = {}
    for k, v in peaks.items():
        out[k] = dict(
            max_gib=max(v.values()),
            median_gib=statistics.median(v.values()),
            by_die_gib=v,
            board_samples=count[k],
        )
    per_die = [peaks[W][i] - value for i, value in peaks[C].items()]
    return dict(
        modes=out,
        savings_gib=dict(
            min=min(per_die), median=statistics.median(per_die), max=max(per_die)
        ),
    )


def diagnostic(measurements):
    """Check work on both dies before summarizing device and allocator metrics."""
    assert set(measurements) == {C, W}
    fixed, diagnostics = {}, {}
    for name, result in measurements.items():
        spec = result["manifest"]
        for k in (
            "devices",
            "shard",
            "base",
            "snapshot",
            "head",
            "samples",
            "act",
            "gate_silu",
            "variant",
            "decode",
            "decode_packet",
            "topk",
            "window",
            "split_router",
        ):
            assert fixed.setdefault(k, spec[k]) == spec[k]
        assert spec["tp_codec"] == name and spec["memory_probe"]
        assert spec["samples"] == len(result["inputs"]) >= 2
        assert result["inputs"] == measurements[C]["inputs"]
        assert not any(
            spec[k] for k in ("profile", "panel", "capture", "placement_log")
        )
        rows = result["runs"]
        assert len(rows) == 2 * (2 + spec["samples"])
        assert {(v["rank"], v["request"]) for v in rows} == {
            (r, n) for r in (0, 1) for n in range(2 + spec["samples"])
        }
        weight = weight_budget(W) if name == W else 0
        for v in rows:
            assert v["codec"] == name
            assert v["peer_weight_layers"] == (48 if name == W else 0)
            assert v["peer_weight_bytes"] == weight
            assert v["prefill_ipc_bytes"] == (64 if name == W else 41) * 2**20
            entry = v["after"]
            assert (
                0
                < entry["allocated"]
                <= entry["peak_allocated"]
                <= entry["peak_reserved"]
                <= entry["device_total"]
            )
            assert entry["device_free"] > 0
        live = [v["after"] for v in rows if v["request"] >= 2]
        diagnostics[name] = dict(
            peer_weights_gib=weight / GIB,
            prefill_ipc_mib=rows[0]["prefill_ipc_bytes"] / 2**20,
            peak_allocated_gib=max(t["peak_allocated"] for t in live) / GIB,
            peak_reserved_gib=max(t["peak_reserved"] for t in live) / GIB,
            min_after_free_gib=min(t["device_free"] for t in live) / GIB,
            after_allocated_gib=max(t["allocated"] for t in live) / GIB,
            warmup_peak_allocated_gib=max(
                v["after"]["peak_allocated"] for v in rows if v["request"] < 2
            )
            / GIB,
        )
    return dict(protocol=fixed, modes=diagnostics)


def match_outputs(a, b, arm, ref):
    def index(study, key):
        pairs = {}
        for s in study:
            for r in s["rows"][key]:
                ident = (
                    r["input_hash"],
                    s["manifest"]["devices"],
                    s["manifest"]["shard"],
                    r["domain"],
                )
                assert ident not in pairs
                pairs[ident] = r["output_hash"]
        return pairs

    x, y = index(a, arm), index(b, ref)
    assert x and x.keys() == y.keys()
    return dict(n=len(x), same=sum(v == y[i] for i, v in x.items()))


def check_diagnostic_code(probe, timed):
    """Only memory instrumentation may differ. No untimed kernel substitution."""
    counts = {}
    for rank in ("0", "1"):

        def binaries(rec):
            return sorted(
                (v["name"], v["binary"], v["first_warmup"], v["graph_capture"])
                for v in rec["jit"]
                if v["first_warmup"] or v["graph_capture"]
            )

        src = dict(probe[rank]["loaded"])
        del src["qwen3_int8/memory_probe.py"]
        key = "qwen3_int8/mlp_worker.py"
        assert src[key] != timed[rank]["loaded"][key]
        src[key] = timed[rank]["loaded"][key]
        assert src == timed[rank]["loaded"]
        assert binaries(probe[rank]) == binaries(timed[rank])
        counts[rank] = len(binaries(timed[rank]))
    return counts


def build(folder, summary):
    doc = load(summary)
    assert doc["source_verified"] and doc["inputs"] == 1440
    assert (
        doc["primary_controls"] == "columnsrep384"
        and doc["hold_controls"] == "columnshold64"
    )
    for name, digest in doc["files"].items():
        assert sha256((folder / (name + ".json")).read_bytes()).hexdigest() == digest

    def read(name):
        return load(folder / (name + ".json"))

    studies = [read("columnsrep384"), read("twinwiderep384")]
    dims, cols = assemble(studies)
    assert len(dims) == 384 and set(cols) == set(MEMBERS)
    for i in MEMBERS:
        assert (
            sum(r["correct"] for r in cols[i])
            == doc["results"]["rep"]["arms"][i]["hits"]
        )
    outputs = {}
    for suffix in ("rep384", "hold64", "retr288"):
        outputs[suffix] = match_outputs(
            read("columns" + suffix), read(suffix), C, "ep2"
        )
    assert sum(v["n"] for v in outputs.values()) == 736
    # The historical ep2 release predates the dedicated 704-question set.
    # Only switch the Prefill transport on exactly the cols3 source commit.
    parent = read("parent3qa704")
    qa = read("columnsqa704")
    qdims, qcols = assemble([read("finalqa704"), parent, qa], True)
    assert len(qdims) == 704 and "e2g32" in qcols
    compiled = check_compiled(
        parent, "e2g32", True, doc["audits"][C]["head"], "e2g32", symbols("e2g32")
    )
    assert compiled["rank_manifests"] == 12
    outputs["qa704"] = match_outputs(qa, parent, C, "e2g32")
    assert sum(v["n"] for v in outputs.values()) == 1440
    c = cluster(dims, cols, C, [W])[W]
    a = doc["results"]["rep"]["paired"][C + "_vs_" + W]
    for key in c:
        assert abs(a[key]["ratio"] - c[key]["ratio"]) < 1.0e-8
    diag = diagnostic({C: read("columns_memory"), W: read("twinwide_memory")})
    proof = read("panel_report")["colsP"]
    assert proof["strict_screen"] and proof["tp"]["torch_chain"]["max_layer_l2"] < 0.01
    for rank in ("0", "1"):
        assert (
            read("colsP_dispatch")[rank]["loaded"]["qwen3_int8/tp_concurrent.py"]
            == studies[0][0]["arms"][C]["dispatch"][rank]["loaded"][
                "qwen3_int8/tp_concurrent.py"
            ]
        )
    return dict(
        audit_sha256=sha256(summary.read_bytes()).hexdigest(),
        sources={k: doc["audits"][k]["head"] for k in (C, W)},
        allocator=diag,
        same_diagnostic_kernels={
            name: check_diagnostic_code(
                read(prefix + "_memory_dispatch"), x[0]["arms"][name]["dispatch"]
            )
            for name, prefix, x in zip((C, W), ("columns", "twinwide"), studies)
        },
        qa_parent_sha256=sha256(
            (folder / "parent3qa704.json").read_bytes()
        ).hexdigest(),
        qa_parent_compiled=compiled,
        sampled=board_peaks(studies),
        whole_board_vs_wide=c,
        identical_to_e2g32=outputs,
        speed_penalty_ms={key: -a[key]["saved_ms"] for key in c},
        wall_increase_fraction=1 / a["wall_s"]["ratio"] - 1,
        same_tokens_primary=a["same_outputs"],
        frozen_gain_retained=doc["results"]["rep"]["paired"][C + "_vs_block"]["wall_s"][
            "saved_ms"
        ]
        / doc["results"]["rep"]["paired"][W + "_vs_block"]["wall_s"]["saved_ms"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dir", type=Path, default=Path(__file__).resolve().parent / "evidence"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary = build(args.dir, args.dir / "columns_audit.json")
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        "same outputs",
        summary["identical_to_e2g32"],
        "delta ms",
        summary["speed_penalty_ms"],
    )
