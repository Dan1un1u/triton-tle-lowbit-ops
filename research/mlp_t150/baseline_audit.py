"""Separate output trajectory stability from answer and grade stability on repeated physical runs."""

from pathlib import Path
import json
from hashlib import sha256
import argparse
from statistics import mean


def h(x):
    return sha256(x).hexdigest()


def runtime(path, shard, arm):
    base = path.name + f"-{shard}-{arm}"
    jp = path / base
    d = json.loads((path.parent / base / "requests.json").read_bytes())
    tree = jp / ("bf16-prefill" if arm == "bf16" else "repo") / "qwen3_int8"
    paths = sorted([p for p in tree.rglob("*.py") if not p.is_symlink()])
    assert paths
    sums = {str(p.relative_to(tree)): h(p.read_bytes()) for p in paths}
    data = {
        k: v
        for k, v in d.items()
        if k not in ("median", "arm_medians", "warmup", "samples")
    }
    assert len(d["samples"]) == 64 and d["forced_tokens"] == 0
    assert d["effective_kv_blocks"] > 0 and not d["options"]["enable_prefix_caching"]
    assert all(
        x["graph_replays"] == 127 for row in d["samples"] for x in row["workers"]
    )
    return dict(
        config=h(json.dumps(data, sort_keys=True).encode()),
        source_files=len(sums),
        source=h(json.dumps(sums, sort_keys=True).encode()),
        input_file=h((tree / "stage_inputs.json").read_bytes()),
        kv_blocks=d["effective_kv_blocks"],
        warmup=[r["output_token_sha256"] for r in d["warmup"]],
    )


def compare(paths):
    by = {}
    for folder in paths:
        cfg = json.loads((folder / "manifest.json").read_bytes())
        key = cfg["shard"]
        assert cfg["samples"] == 64
        assert key not in by
        by[key] = (
            folder,
            cfg["devices"],
            json.loads((folder / "rows.json").read_bytes()),
        )
    assert sorted(by) == list(range(6))
    return by


def measure(pairs):
    assert len(pairs) > 0
    obj = dict(
        n=len(pairs),
        tokens_equal=sum(a["output_hash"] == b["output_hash"] for a, b in pairs),
        correct_equal=sum(a["correct"] == b["correct"] for a, b in pairs),
        pass_to_fail=sum(a["correct"] and not b["correct"] for a, b in pairs),
        fail_to_pass=sum(b["correct"] and not a["correct"] for a, b in pairs),
    )
    if all("answer_sha" in a and "answer_sha" in b for a, b in pairs):
        obj["extracted_equal"] = sum(
            a["answer_sha"] == b["answer_sha"] for a, b in pairs
        )
    for key in ("fields", "token_f1"):
        if all(key in a and key in b for a, b in pairs):
            obj[key + "_mean_absolute_change"] = mean(
                abs(a[key] - b[key]) for a, b in pairs
            )
    return obj


def run(first, second):
    out = {}
    for arm in ("bf16", "native", "block"):
        meta = []
        rows = []
        for j, (x, dev, d1) in first.items():
            y, dev2, d2 = second[j]
            assert dev == dev2
            info, info2 = [runtime(z, j, arm) for z in (x, y)]
            fields = [k for k in info if info[k] != info2[k]]
            assert not set(fields) - {"warmup"}, (j, arm, fields)
            meta.append(dict(devices=dev, shard=j, fields=fields, **info))
            for a, b in zip(d1[arm], d2[arm]):
                assert a["input_hash"] == b["input_hash"] and a["domain"] == b["domain"]
                rows.append((a, b))
        out[arm] = dict(
            meta=meta,
            all=measure(rows),
            domain={
                k: measure([(a, b) for a, b in rows if a["domain"] == k])
                for k in ("hotpot", "squad", "lookup")
            },
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=Path, nargs=6, required=True)
    p.add_argument("--second", type=Path, nargs=6, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("require assertions")
    report = run(compare(args.first), compare(args.second))
    args.output.write_text(json.dumps(report, indent=1))
    print({k: row["all"] for k, row in report.items()})
