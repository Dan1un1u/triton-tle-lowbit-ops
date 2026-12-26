"""Record the actual projection outputs entering the unmodified 48-layer handoff."""

import argparse
import json
from collections import Counter
from pathlib import Path

import reserve
from bw1000_official_aiter_graph import publish, sample_request
from pv_common import (
    BASE,
    CASE_HASH,
    CASES,
    inputs,
    install,
    rpc,
    sampler,
    sha,
    token_hash,
)


def build_audit():
    import torch
    from bw1000_attention_wave_worker import pipeline

    if Path("/work/proof.json").is_file():
        from pv_worker import Audit as BaseAudit
    else:
        from bw1000_decode_load_worker import Audit as BaseAudit

    class Audit(BaseAudit):
        def arm_pv_input_capture(self, reduced=False, front=False, all_chunks=False):
            from vllm_hcu.v1.attention.backends.flash_attn import FlashAttentionImpl

            self.output_view = Path("/captured")
            assert self.output_view.is_dir()
            trace = self._bw_trace = Counter()
            old = FlashAttentionImpl.forward
            write = pipeline.shared.write_paged_kv

            def cpu(x):
                assert x.dtype == torch.bfloat16
                return x.detach().to("cpu", memory_format=torch.contiguous_format)

            def capture_kv(k, v, *rest, **kwargs):
                if k.shape[0] == 8192:
                    assert v.shape == k.shape == (8192, 4, 128)
                    index = trace["kv"]
                    assert index == trace["q"]
                    layer = index % 48
                    chunk = 1 + index // 48
                    if (not reduced or layer in reserve.LAYERS or (all_chunks and chunk == 1)) and (
                        not front or chunk == 1
                    ):
                        torch.save((cpu(k), cpu(v)), self.output_view / f"kv-{chunk}-{layer}.pt")
                    trace["kv"] += 1
                return write(k, v, *rest, **kwargs)

            def capture_q(owner, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
                if attn_metadata is not None and attn_metadata.max_query_len == 8192:
                    index = trace["q"]
                    names = layer.layer_name.split(".")
                    lid = int(names[names.index("layers") + 1])
                    chunk = attn_metadata.max_seq_len // 8192
                    assert index == (chunk - 1) * 48 + lid and trace["kv"] == index + 1, (
                        index,
                        lid,
                        chunk,
                        trace,
                    )
                    assert query.shape == (8192, 32, 128)
                    if (all_chunks or ((chunk == 1) if front else (chunk > 1))) and (
                        not reduced or lid in reserve.LAYERS or (all_chunks and chunk == 1)
                    ):
                        torch.save(cpu(query), self.output_view / f"q-{chunk}-{lid}.pt")
                    trace["q"] += 1
                return old(owner, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)

            FlashAttentionImpl.forward = capture_q
            pipeline.shared.write_paged_kv = capture_kv
            return True

        def next_probe(self, name):
            assert name in ("base", "squad96", "lookup277", *reserve.NAMES, *reserve.CONFIRM_NAMES)
            self._bw_trace.clear()
            self.output_view = Path("/captured") / name
            self.output_view.mkdir(mode=0o700)
            return True

        def capture_hits(self):
            return dict(self._bw_trace)

    return Audit


if __name__ == "pv_capture":
    Audit = build_audit()


def extras(reserved=False, confirmation=False):
    import sys

    from transformers import AutoTokenizer

    root = Path("/models/Qwen3-30B-A3B-Instruct-2507")
    data = json.loads((CASES / "heldout.json").read_bytes())
    proof = json.loads((CASES / "source.json").read_bytes())
    assert sha(json.dumps(proof, sort_keys=True).encode()) == CASE_HASH
    assert sha((CASES / "stage_lookup.py").read_bytes()) == proof["files"]["stage_lookup.py"]
    assert token_hash(data["squad"]) == "37e927c9bbd311cca765d5980a543a4851ff834bfb0a03b65df6ceda93e444d6"
    sys.path.insert(0, str(CASES))
    import stage_lookup

    assert Path(stage_lookup.__file__).resolve().parent == CASES
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    assert data["lookup_seed"] == 277
    lookup, _, _ = stage_lookup.example(tok, 277)
    rows = {"squad96": data["squad"], "lookup277": lookup}
    if reserved:
        file = "confirmation.json" if confirmation else "reserve.json"
        rows = json.loads((CASES / file).read_bytes())
        reserve.check(rows, confirmation)
        for seed in reserve.NEW_SEEDS if confirmation else reserve.SEEDS:
            rows["lookup" + str(seed)] = stage_lookup.example(tok, seed)[0]
        names = reserve.CONFIRM_NAMES if confirmation else reserve.NAMES
        assert set(rows) == set(names) and len({token_hash(v) for v in rows.values()}) == len(names)
    for prompt in rows.values():
        assert len(prompt) == 32768 and token_hash(prompt) not in proof["inputs"]
    return rows


def main():
    from vllm import LLM

    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument(
        "--reserve", action="store_true", help="Six unscored prompts, eight sensitive layers"
    )
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--combined", action="store_true", help="Save all three trajectories in one engine")
    parser.add_argument(
        "--front", action="store_true", help="Save only the first 8192-token QKV of each layer"
    )
    parser.add_argument(
        "--all-chunks",
        action="store_true",
        help="Include the first-chunk Q and run the selected first-chunk recipe",
    )
    parser.add_argument("--variant", type=int)
    parser.add_argument("--tail", type=int, default=256)
    args = parser.parse_args()
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_capture.Audit",
    )
    prompts = extras() if args.heldout else {"": inputs()[0]}
    if args.combined:
        assert not args.heldout
        prompts = {"base": inputs()[0], **extras()}
    assert not args.confirmation or args.reserve
    if args.reserve:
        assert not args.heldout and not args.combined
        prompts = extras(True, args.confirmation)
    assert not (args.front and args.all_chunks)
    assert (args.variant is not None) == Path("/work/proof.json").is_file()
    engine = LLM(**options)
    report = install(engine, True, False)
    if args.variant is not None:
        proof = json.loads(Path("/work/proof.json").read_bytes())
        assert args.tail == proof["args"]["tail"] and proof["verified"]
        assert args.variant in proof["args"]["variants"]
        keys = ([8192] if args.all_chunks else []) + [16384, 24576, 32768]
        report.update(rpc(engine, "arm_pv", args.variant, keys, args.tail))
        assert rpc(engine, "select_pv", True)
    assert rpc(engine, "arm_pv_input_capture", args.reserve, args.front, args.all_chunks)
    report["all_chunks"] = args.all_chunks
    report["first_only"] = args.front
    if args.all_chunks:
        report["first_layers"] = list(range(48))
    report["saved_layers"] = list(reserve.LAYERS) if args.reserve else list(range(48))
    for name, prompt in prompts.items():
        if name:
            assert rpc(engine, "next_probe", name)
        report["input_hash"] = token_hash(prompt)
        report["diagnostic_only"] = sample_request(engine, prompt, sampler(), 0)
        audit = report["diagnostic_only"]["audit"]
        assert audit["graph_replays"] == 127 and audit["frozen_output_steps"] == 128
        if args.variant is not None:
            assert audit["pv"]["variant"] == args.variant
            assert audit["pv"]["calls"] == sum(len(l) for l in report["coverage"].values())
        report["counts"] = rpc(engine, "capture_hits")
        assert report["counts"] == {"kv": 192, "q": 192}
        report["complete"] = True
        publish(Path("/captured") / name / "inputs.json", report)
        print(name, report["input_hash"], report["counts"], flush=True)


if __name__ == "__main__":
    main()
