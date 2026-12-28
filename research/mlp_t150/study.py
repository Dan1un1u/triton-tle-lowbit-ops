"""Revalidate original logs on the host. Emit a shareable summary free of prompts or weights."""

import argparse
from collections import Counter
import qa_extra
import squad_complement as extra
import json
from pathlib import Path
from run import HERE, check, hf, save, digest


def load(path):
    return json.loads(path.read_bytes())


def verify(root):
    meta = load(root / "manifest.json")
    rank0, rank1 = map(int, meta["devices"].split(","))
    assert rank0 % 2 == 0 and rank0 + 1 == rank1
    shard = meta["shard"]
    n = meta["samples"]
    rows = load(root / "rows.json")
    summary = dict(manifest=meta, rows=rows, arms={})
    held = meta.get("heldout", False)
    for name, data in rows.items():
        assert len(data) == n
        custom = name not in ("bf16", "native", "block")
        role = "block" if custom else name
        suffix = "-dev" if custom else ""
        tag = f"{root.name}-{shard}-{role}{suffix}"
        job = root / tag
        # Do not trust just a compact table or a successful process status.
        assert data == hf.audit.audit(root, shard, role, suffix, n)
        rep = root.parent / tag / "requests.json"
        audit = load(rep)
        assert len({r["input_hash"] for r in data}) == n
        assert all((not s.get("_tokens") and s["workers"]) for s in audit["samples"])
        values = summary["arms"][name] = dict(
            counts=Counter(r["domain"] for r in data),
            request_log_sha256=digest(rep),
            natural=True,
            graph=audit["effective_graph"],
            replays_by_rank={
                str(i): sum(
                    w["graph_replays"]
                    for s in audit["samples"]
                    for w in s["workers"]
                    if w["rank"] == i
                )
                for i in (0, 1)
            },
        )
        if "separate_prefill_rope" in meta:
            from instrument_control import check_separate

            assert name in ("native", "bf16")
            origin = job / ("bf16-prefill" if role == "bf16" else "repo") / "qwen3_int8"
            assert all(
                digest(origin / file) == h
                for file, h in meta["separate_prefill_rope"][name].items()
            )
            values["out_of_place"] = check_separate(rep.parent, n)
        if custom and meta.get("tp_codec", "").startswith("seq"):
            values["sequence"] = {
                str(i): load(rep.parent / f"seq-r{i}.json") for i in (0, 1)
            }
        if meta.get("sensors"):
            readings = load(job / "telemetry.json")
            eligible = [
                x
                for x in readings
                if "devices" in x and x.get("warmup") == 2 and x.get("completed", n) < n
            ]
            assert all(
                set(v["devices"]) == set(meta["devices"].split(",")) for v in eligible
            )
            values["telemetry"] = dict(
                count=len(eligible),
                sensor_errors=sum("error" in v for v in readings),
                points=eligible,
                interval=meta["sensors"],
                sha256=digest(job / "telemetry.json"),
            )
        if role == "block":
            assert hf.audit_kernels(audit["samples"], []) == load(job / "kernels.json")
            values["pv_sources"] = load(job / "sources.json")["source"]
            values["pv_text"] = {
                key: value["sections"]
                for key, value in load(job / "kernels.json")["0"].items()
            }
        if custom:
            info = load(job / "mlp.json")
            assert not any(
                info[k] for k in ("capture", "profile", "paired")
            ) and not info.get("panel")
            assert info["variant"] == meta["variant"]
            check(job, info, n, save_file=False)
            values.update(mlp=info, dispatch=load(job / "dispatch.json"))
        if held:
            assert values["counts"] == (
                {"squad": extra.count(shard)}
                if meta.get("extra_squad")
                else qa_extra.counts(shard)
                if meta.get("qa704")
                else {"lookup": 48}
                if meta.get("retrieval")
                else {"squad": 16, "lookup": 16}
            )
            input_path = (
                job
                / ("bf16-prefill" if role == "bf16" else "repo")
                / "qwen3_int8/stage_inputs.json"
            )
            assert digest(input_path) == meta["input_sha256"]
            if meta.get("extra_squad"):
                assert meta["extra_squad"] == extra.INDEX
                extra.check(
                    data,
                    shard,
                    meta["input_sha256"],
                    extra.index(HERE / "evidence/extra_squad_index.json"),
                )
            if meta.get("qa704"):
                qa_extra.check(data, shard, meta["input_sha256"])
            if meta.get("retrieval"):
                stored = load(input_path)
                assert sorted(
                    entry[1] for entry in stored if entry[0] == "lookup"
                ) == list(range(408 + 48 * shard, 456 + 48 * shard))
    assert all(
        len({(t["input_hash"], t["domain"]) for t in group}) == 1
        for group in zip(*rows.values())
    )
    if not held:
        fixed = {
            r["values"]["block"]["input_hash"]: r["values"]["block"]["domain"]
            for r in load(HERE.parent / "pv_quant/stage_pairs.json")
            if r["board"] == shard
        }
        for data in rows.values():
            assert all(fixed[r["input_hash"]] == r["domain"] for r in data)
    return summary


def main():
    if not __debug__:
        raise ValueError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = [verify(x) for x in a.jobs]
    save(a.output, report)


if __name__ == "__main__":
    main()
