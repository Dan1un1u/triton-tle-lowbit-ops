"""Run a sealed panel in the existing one-card production graph, without token forcing."""
import json
from pathlib import Path

from holdout_prepare import PROTOCOL, check, digest, fingerprint
from scoring import grade

DATA = Path("/heldout")


def validate(row, portable, binary):
    audit = row["audit"]
    assert audit["natural_sampling"] and audit["graph_replays"] == 127
    scheduled = [8192] * 4 + [1] * 127
    assert audit["scheduled_items"] in (scheduled, scheduled + [0])
    if portable:
        assert row["projection_arm"] == "candidate"
        assert row["bounded_routes"]["calls"] == 192
        assert audit["portable_prefill_dispatch"]["prefill_native_int8_qk"] == 192
        assert row["long_mixed_launches"] == {24576: 96, 32768: 96}
        assert row["long_history_sha256"] == {24576: binary, 32768: binary}
        assert row["early_kv_launches"] == row["direct_query_native_launches"] == {8192: 48, 16384: 48}
    ids = row.pop("natural_token_ids")
    assert len(ids) == 128
    return ids


def evaluate(engine, args, rpc, report, warmup, ask):
    from transformers import AutoTokenizer
    from p800_portable_progress import publish

    if not __debug__:
        raise RuntimeError("No optimized Python for validation")
    manifest = check(DATA)
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    portable = args.arm == "portable"
    builds = json.loads(Path("/probe/k640-build.json").read_bytes()) if portable else {}
    assert report["effective_graph_mode"] == "FULL_DECODE_ONLY" and report["device_uuid"]
    result = dict(protocol=PROTOCOL, arm=args.arm, sampler="natural-greedy-128-before-eos",
                  manifest=digest(DATA / "manifest.json"), device_uuid=report["device_uuid"],
                  vllm=report["vllm"], graph=report["effective_graph_mode"],
                  binaries={k: builds[k] for k in ("binary", "early", "sampler")} if portable else {},
                  completed=False, samples=[])
    engine._p800_natural_sampling = True
    assert rpc(engine, "set_p800_natural_sampling", True) == [0]
    for i in (range(-4, 0) if portable else range(2)):
        row = ask(warmup, i)
        assert row["audit"]["natural_sampling"] and len(row.pop("natural_token_ids")) == 128
        report["warmup"].append({"wall_s": row["wall_s"]})
    with (DATA / "questions.jsonl").open(encoding="utf-8") as stream:
        for i, (meta, line) in enumerate(zip(manifest["cases"], stream, strict=True)):
            item = json.loads(line)
            domain, _, request = meta
            assert item[0] == domain and fingerprint(item[1]) == request
            row = ask(item[1], i)
            ids = validate(row, portable, builds.get("binary"))
            marks = grade(tok, item, ids)
            result["samples"].append(dict(domain=domain, input_hash=request, score=marks,
                                          graph_replays=row["audit"]["graph_replays"]))
            if (i + 1) % 8 == 0 or not i:
                # Scores are persisted only for the local verifier. Do not tune on partial results.
                publish(args.output, result)
                print("P800_HOLDOUT", args.arm, i + 1, flush=True)
    assert len(result["samples"]) == 384
    result["completed"] = True
    publish(args.output, result)
