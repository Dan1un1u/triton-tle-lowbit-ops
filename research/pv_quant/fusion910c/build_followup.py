"""Reserve 1,024 more HotpotQA questions for a single locked policy.

No model outputs, timing observations or prompt difficulty enter the sample.
The native vLLM runner accepts at most 512 examples per invocation.
"""

from pathlib import Path
import json
import sys

from build_unseen import FIRST, SECOND, PINS, read_verified, unused
from tasks import RESERVED


def reserve(root, tokenizer, prior, output):
    from tokenizers import Tokenizer

    src = root / "fresh1/src"
    from hashlib import sha256

    for name, pin in PINS.items():
        assert sha256((src / name).read_bytes()).hexdigest() == pin
    sys.path.insert(0, str(src))
    import prepare_short_qa as base
    import fresh_inputs as nxt

    assert base.digest(tokenizer) == nxt.TOKENIZER
    tok = Tokenizer.from_file(str(tokenizer))
    original = [
        (root / "qa32/inputs", FIRST),
        (root / "fresh1/inputs", SECOND),
        (prior / "fresh1/inputs", RESERVED),
    ]
    used_ids, used_inputs = set(), set()
    for folder, pin in original:
        data = read_verified(folder / "manifest.json", pin)
        assert data["template_sha256"] == base.TEMPLATE
        assert data["data_sha256"] == base.DATA
        for batch in data["batches"]:
            for item in read_verified(folder / batch["file"], batch["sha256"]):
                assert item["request_sha256"] not in used_inputs
                used_inputs.add(item["request_sha256"])
                if item["domain"] == "hotpot":
                    used_ids.add(item["id"])
    assert len(used_inputs) == 2740 and len(used_ids) == 1536
    texts, pool = base.hotpot(
        read_verified(root / "qa_public/hotpot-dev.json", base.PINS["hotpot"])
    )
    first, second, _ = nxt.select(pool, "hotpot")
    group, available = unused(
        pool,
        first + second,
        1536,
        lambda x: base.key("sample", "hotpot", x[0]),
        nxt.normalize,
    )
    assert available == 6381
    old = first + second + group[:512]
    assert {base.key("row", "hotpot", x[0]) for x in old} == used_ids
    new = group[512:]
    old_q = {nxt.normalize(x[1]) for x in old}
    new_q = {nxt.normalize(x[1]) for x in new}
    assert len(new_q) == 1024 and new_q.isdisjoint(old_q)
    encoded = nxt.encode_all(tok, "hotpot", texts, new)
    for label in ("fresh512a", "fresh512b"):
        folder = output / label / "fresh1/inputs"
        folder.mkdir(parents=True, exist_ok=False)
        manifest = dict(
            version=base.VERSION,
            data_sha256=base.DATA,
            template_sha256=base.TEMPLATE,
            tokenizer_sha256=nxt.TOKENIZER,
            builder_sha256=base.digest(__file__),
            total=512,
            batches=[],
            sampling="after-2740-hotpot-v1",
            arm=label,
            previous=[FIRST, SECOND, RESERVED],
        )
        for index in range(8):
            rows = [next(encoded) for _ in range(64)]
            for row in rows:
                assert row["id"] not in used_ids
                assert row["request_sha256"] not in used_inputs
                used_ids.add(row["id"])
                used_inputs.add(row["request_sha256"])
            path = folder / f"block{index:02d}.json"
            path.write_text(json.dumps(rows, separators=(",", ":")))
            manifest["batches"].append(
                dict(file=path.name, count=64, sha256=base.digest(path))
            )
        path = folder / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(label, base.digest(path), flush=True)
    assert next(encoded, None) is None
    assert len(used_inputs) == 3764 and len(used_ids) == 2560


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    reserve(*map(Path, sys.argv[1:]))
