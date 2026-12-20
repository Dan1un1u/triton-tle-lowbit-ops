"""Capture one signed-off 32K input by its request digest for paired diagnosis.

Only token IDs are carried into the worker. No answer, prior output, or C8
activation from the original traversal is needed. A second panel can replay a
different binary on the same capture rather than depending on determinism
of an upstream MoE run. Do not add the diagnostic to the benchmark corpus.
"""

import hashlib
import json
import struct
import sys
from pathlib import Path


def request(manifest, wanted):
    from prepare_longbench import DATA, TEMPLATE, VERSION, digest

    data = json.loads(manifest.read_text(encoding="utf8"))
    assert data["version"] == VERSION
    assert data["data_sha256"] == DATA and data["template_sha256"] == TEMPLATE
    rows = [z for z in data["samples"] if z.get("request_sha256") == wanted]
    if len(rows) != 1 or not rows[0]["eligible"]:
        raise ValueError("Need one eligible request SHA-256 from the prepared manifest")
    for batch in data["batches"]:
        path = (manifest.parent / batch["file"]).resolve(strict=True)
        assert path.parent == manifest.parent and digest(path) == batch["sha256"]
        for example in json.loads(path.read_bytes()):
            if example["request_sha256"] != wanted:
                continue
            assert example["id"] == rows[0]["id"]
            ids = example["input"]
            assert len(ids) == 32768
            assert hashlib.sha256(struct.pack("<32768I", *ids)).hexdigest() == wanted
            return ids
    raise ValueError("No matching batch")


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    if len(sys.argv) < 4:
        raise SystemExit(
            "recheck.py MANIFEST REQUEST_SHA256 WORK --mid WORK ... --transfer --capture"
        )
    manifest = Path(sys.argv.pop(1)).resolve(strict=True)
    wanted = sys.argv.pop(1)
    ids = request(manifest, wanted)
    import live

    parent = live.patch

    def custom(m, stage, args, cfg):
        assert args.transfer and args.natural and not args.shift and not args.rounds
        assert args.capture and not args.teacher
        parent(m, stage, args, cfg)
        (stage / "recheck-input.json").write_text(json.dumps(ids), encoding="ascii")
        (stage / "heldout.py").write_text(
            """def code_prompt(n):
    import json
    from pathlib import Path
    tokens = json.loads(Path(__file__).with_name("recheck-input.json").read_bytes())
    assert n == len(tokens) == 32768
    return tokens
""",
            encoding="utf8",
        )
        m.replace_once(
            stage / "bench_c8_vllm_32k.py",
            "synthetic-python-static-kv-v1",
            "paired-recheck-" + wanted[:16],
        )

    live.patch = custom
    live.main()


if __name__ == "__main__":
    main()
