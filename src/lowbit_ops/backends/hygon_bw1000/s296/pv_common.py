"""One-request graph audits shared by fixed-trajectory and natural evaluation."""

import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

from bw1000_official_aiter_graph import (
    load_workload,
    metric_time,
    publish,
    sample_request,
    token_hash,
)

BASE = Path("/frozen/baseline")
CASES = Path("/cases")
CASE_HASH = "5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714"


def sha(data):
    return hashlib.sha256(data).hexdigest()


RECALL_COUNT = 240
RECALL_HASH = sha(f"{CASE_HASH}/lookup/0:{RECALL_COUNT}".encode())


def read_inputs(shards, limit, *, extra_recall=False):
    """Run the exact T150 case generator and scoring code against pinned files."""
    from transformers import AutoTokenizer

    meta = json.loads((CASES / "source.json").read_bytes())
    assert sha(json.dumps(meta, sort_keys=True).encode()) == CASE_HASH
    for f, want in meta["files"].items():
        assert sha((CASES / f).read_bytes()) == want, f
    sys.path.insert(0, str(CASES))
    import stage_eval
    import stage_lookup
    import stage_qa

    for m in (stage_eval, stage_lookup, stage_qa):
        assert Path(m.__file__).resolve().parent == CASES
    root = Path("/models/Qwen3-30B-A3B-Instruct-2507")
    assert sha((root / "tokenizer.json").read_bytes()) == stage_eval.TOKENIZER
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    seen = set()
    examples = []
    panel = Path("/unseen")
    if (panel / "panel.json").exists():
        from unseen import verify
        assert not extra_recall and not limit and shards == list(range(6))
        secondary = verify(panel)
        assert set(secondary["inputs"]).isdisjoint(meta["inputs"])
        for j in shards:
            rows = json.loads((panel / f"shard{j}.json").read_bytes())
            assert len(rows) == 64
            for row_index, item in enumerate(rows):
                h = token_hash(item[1])
                assert h not in seen and len(item[1]) == 32768 and secondary["inputs"][h] == item[0]
                seen.add(h)
                examples.append((j, row_index, item))
        assert seen == set(secondary["inputs"]) and len(seen) == 384
        return examples, lambda item, ids: stage_eval.grade(tok, item, ids)
    assert shards and len(shards) == len(set(shards))
    if extra_recall:
        if limit or shards != list(range(6)):
            raise ValueError("Do not mix extra recall with the stage shards or a reduced case count")
        for seed in range(RECALL_COUNT):
            item = ["lookup", *stage_lookup.example(tok, seed)]
            h = token_hash(item[1])
            assert h not in seen and h not in meta["inputs"] and len(item[1]) == 32768
            seen.add(h)
            examples.append((-1, seed, item))
        return examples, lambda item, ids: stage_eval.grade(tok, item, ids)
    for shard in shards:
        rows = json.loads((CASES / f"shard{shard}.json").read_bytes())
        assert len(rows) == 64
        for index, item in enumerate(rows):
            if item[0] == "lookup":
                item[1:] = stage_lookup.example(tok, item[1])
            h = token_hash(item[1])
            assert h not in seen and len(item[1]) == 32768 and meta["inputs"][h] == item[0]
            seen.add(h)
            examples.append((shard, index, item))
    if len(shards) == 6:
        assert seen == set(meta["inputs"])
    if limit:
        assert 1 <= limit <= len(examples)
        first = [
            next(i for i, x in enumerate(examples) if x[2][0] == domain)
            for domain in ("hotpot", "squad", "lookup")
        ]
        examples = [examples[i] for i in first + [i for i in range(len(examples)) if i not in first]][
            :limit
        ]
    return examples, lambda item, ids: stage_eval.grade(tok, item, ids)


def rpc(engine, name, *args):
    (one,) = engine.collective_rpc(name, timeout=120, args=args)
    return one


def inputs():
    return load_workload(BASE / "trajectory.json")


class NaturalAudit:
    """Keep counters but remove the fixed sampler after disabling any profiling wrappers."""

    def save_real_sampler(self):
        self._clean_sampler = self.model_runner._sample
        return True

    def enable_natural(self):
        self.model_runner._sample = self._clean_sampler
        return self.model_runner._sample is self._clean_sampler


def install(engine, custom, natural):
    cfg = engine.llm_engine.vllm_config
    assert cfg.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
    assert cfg.cache_config.num_gpu_blocks == 520 and cfg.cache_config.block_size == 64
    assert cfg.scheduler_config.max_num_batched_tokens == 8192
    assert cfg.scheduler_config.max_num_seqs == 1 and not cfg.cache_config.enable_prefix_caching
    if natural:
        assert rpc(engine, "save_real_sampler")
    dispatch = rpc(engine, "install_native_audit", inputs()[1])
    assert dispatch["visible_devices"] == 1
    assert dispatch["pci_bus_id"] == int(os.environ["BW1000_EXPECTED_PCI_BUS"])
    report = dict(
        complete=False,
        natural=natural,
        dispatch=dispatch,
        graph_mode="FULL_DECODE_ONLY",
        pages=520,
        chunk=8192,
        input_tokens=32768,
        output_tokens=128,
        samples=[],
        warmup=[],
    )
    if custom:
        capture = report["capture"] = rpc(engine, "portable_capture")
        assert all(
            capture[k] == 48 for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
        )
        recipe = json.loads(Path("prefill-r18-qkv-closed-recipe.json").read_text())
        assert rpc(engine, "configure_prefill_recipe", recipe) == recipe
        assert rpc(engine, "set_profiling_wrappers", False)["enabled"] is False
    if natural:
        assert rpc(engine, "enable_natural") is True
    return report


def natural_request(engine, sampler, prompt):
    assert rpc(engine, "begin_native_request") == 0
    begin = time.perf_counter()
    (req,) = engine.generate([{"prompt_token_ids": prompt}], sampler, use_tqdm=False)
    elapsed = time.perf_counter() - begin
    audit = rpc(engine, "finish_native_request")
    ids = list(req.outputs[0].token_ids)
    assert len(ids) == 128 and audit["frozen_output_steps"] == 0
    assert audit["graph_replays"] == 127 and [n for n in audit["scheduled_items"] if n > 1] == [8192] * 4
    m = req.metrics
    assert m is not None and not getattr(m, "is_corrupted", False)
    begin = metric_time(m, "scheduled_ts", "first_scheduled_time")
    first = metric_time(m, "first_token_ts", "first_token_time")
    end = metric_time(m, "last_token_ts", "last_token_time")
    assert end > first > begin and elapsed > 0
    return dict(
        input_hash=token_hash(prompt),
        output_hash=token_hash(ids),
        prefill_s=first - begin,
        decode_s=end - first,
        wall_s=elapsed,
        tpot_ms=(end - first) * 1000 / 127,
        audit=audit,
    ), ids


def sampler(natural=False):
    from vllm import SamplingParams

    # During natural generation, EOS must be a legal greedy token. The
    # request continues for all 127 decode graph replays independent of EOS.
    return SamplingParams(
        temperature=0.0, max_tokens=128, min_tokens=0 if natural else 128, ignore_eos=True
    )


def measure(engine, report, args, warmup=2, after_first=None):
    fixed, _ = inputs()
    natural = report["natural"]
    params = sampler(natural)
    extra = getattr(args, "extra_recall", False)
    if extra and not natural:
        raise ValueError("Supplementary recall is a natural generation check only")
    if natural:
        report["sampling"] = dict(
            temperature=params.temperature,
            min_tokens=params.min_tokens,
            max_tokens=params.max_tokens,
            ignore_eos=params.ignore_eos,
        )
        cases, grade = read_inputs(args.shards, args.limit, extra_recall=extra)
        if Path("/unseen/panel.json").exists():
            from unseen import PROTOCOLS, digest
            seal=digest(Path("/unseen/panel.json"))
            report.update(case_set=seal, source_set=CASE_HASH, shards=args.shards, independent=PROTOCOLS[seal])
        elif extra:
            report.update(case_set=RECALL_HASH, shards=[-1], source_set=CASE_HASH)
        else:
            report.update(case_set=CASE_HASH, shards=args.shards)
    else:
        cases = [None] * args.rounds
    output = Path("requests.json")
    publish(output, report)
    for i in range(-warmup, len(cases)):
        if natural:
            item = cases[i][2] if i >= 0 else None
            row, ids = natural_request(engine, params, item[1] if item else fixed)
            if item:
                row.update(shard=cases[i][0], index=cases[i][1], domain=item[0], score=grade(item, ids))
        else:
            row = sample_request(engine, fixed, params, i)
        if i == -warmup and after_first:
            after_first()
        print(
            report["arm"], i, *(round(row[k], 6) for k in ("prefill_s", "decode_s", "wall_s")), flush=True
        )
        report["warmup" if i < 0 else "samples"].append(row)
        if i < 4 or i % 4 == 3:
            publish(output, report)
        if natural and i == 15 and all(r["score"]["response_tokens"] == 128 for r in report["samples"]):
            raise RuntimeError(
                "No legal <|im_end|> in first 16. Recheck greedy sampling before continuing."
            )
    report["median"] = {
        k: statistics.median(x[k] for x in report["samples"]) for k in ("prefill_s", "decode_s", "wall_s")
    }
    report["complete"] = True
    publish(output, report)
    print(report["median"], flush=True)


def add_evaluation(parser):
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--extra-recall", action="store_true", help="Use separate recall seeds 0..239 only")
    parser.add_argument("--shards", type=int, choices=range(6), nargs="+", default=list(range(6)))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=5)
