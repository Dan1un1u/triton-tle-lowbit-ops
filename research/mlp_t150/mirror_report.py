"""Separate the memory actually allocated from paired runs keeping full mirrors."""

import argparse
from pathlib import Path
import json
from statistics import mean
import tp_modes
from paired_stats import deltas
from gate_ownership import quantile


def audit(root, control, arms):
    def read(key):
        return json.loads((root / (key + ".json")).read_text())

    ref = read(control + "_info")
    loads = read("load0")
    assert len(loads) == 192
    assert read("load1") == loads
    pairs = read(control)
    old, active_control = list(pairs)
    assert (old, active_control) in (
        ("seq48wave", "seq48tail"),
        ("seq48tail", "seq48line"),
        ("seq48line", "seq48wide"),
    )
    reference = "seq48wave" if old == "seq48wave" else active_control
    v = deltas(pairs[old], pairs[active_control])
    assert v["same_tokens"] == v["n"]
    out = dict(paired=v, modes={})
    for name in [control] + list(arms):
        info = read(name + "_info")
        mode = info["tp_codec"]
        assert mode in tp_modes.OWNER
        for k in (
            "devices",
            "shard",
            "base",
            "decode",
            "decode_packet",
            "gate_silu",
            "act",
            "window",
        ):
            assert info[k] == ref[k], k
        assert 0 < info["samples"] <= ref["samples"] == len(pairs[reference])
        engines = read(name + "_dispatch")
        expected = tp_modes.weight_budget(mode)
        n = tp_modes.PARTIAL.get(mode, 128)
        free = []
        ids = None
        for i in range(2):
            cfg = read(name + "_mem" + str(i))
            assert (
                cfg["rank"] == i
                and cfg["layers"] == 48
                and not cfg["streamed_for_audit"]
            )
            assert cfg["weight_bytes"] == cfg["prepared_bytes"] == expected
            assert cfg["equal_weight_scale_layers"] == list(range(48))
            jits = engines[str(i)]["jit"]
            extra = (
                tp_modes.LINE_KERNELS if mode in tp_modes.LINE else ("_wave", "_flush")
            )
            for k in (*tp_modes.OWNER_KERNELS, *extra, "_piece", "_finish_packed"):
                ops = [x for x in jits if x["name"] == k]
                assert sum(v["first_warmup"] for v in ops) == 192 * (
                    2 if k == "_finish_packed" else 1
                ), (k, mode)
                if k in ("_owner_gate", "_piece", "_strip_tx") and any(
                    v["first_warmup"] for v in ops
                ):
                    assert all(v["int8_mma"] for v in ops)
            if n < 128:
                assert (
                    not cfg["full_shape_for_diagnostics"]
                    and cfg["executed_peer_rows"] == n
                )
                assert cfg["calibration"] == "first_warmup_chunk"
                if ids is not None:
                    assert cfg["peer_gate_experts"] == ids
                ids = cfg["peer_gate_experts"]
                assert len(ids) == 48 and all(
                    len(v) == n and sorted(set(v)) == v and v[0] >= 0 and v[-1] < 128
                    for v in ids
                )
            free.append(cfg["free"])
        row = dict(
            run=name,
            lock=info["head"],
            mirror_gib=expected / 2**30,
            free_gib=[x / 2**30 for x in free],
            gate_experts=n,
        )
        if n < 128:
            # Replay on historical counts. This isn't total link traffic; it
            # excludes extra tail sharing, indices, fences, and protocol bytes.
            vals = [
                1 - sum(x[e] for e in ids[i % 48]) / sum(x) for i, x in enumerate(loads)
            ]
            row["held_load_probe"] = dict(
                mean_miss=mean(vals),
                miss_p95=quantile(vals, 0.95),
                worst_miss=max(vals),
                mean_two_way_cold_mib=mean(vals) * 65536 * 384 * 2 / 2**20,
            )
            active = read(name)
            assert len(active) == 1
            assert list(active) == [
                f"dual_square_d_down_r_both_split_window_exact_boundary_{mode}_packet"
            ]
            # Standalone engine may run an exact prefix of a longer paired panel.
            d = deltas(pairs[reference][: info["samples"]], next(iter(active.values())))
            assert d["same_tokens"] == d["n"] == info["samples"]
            if reference == "seq48wave":
                row["separate_engine_vs_wave"] = d
            else:
                row["reference"] = reference
                row["separate_engine"] = d
        out["modes"][mode] = row
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).parent / "evidence")
    p.add_argument("--control", default="tailAB")
    p.add_argument("--arms", nargs="+", default=["mixLive"])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.root, a.control, a.arms)
    a.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for mode, d in result["modes"].items():
        print(
            mode,
            round(d["mirror_gib"], 3),
            round(min(d["free_gib"]), 3),
            d.get("held_load_probe"),
        )
