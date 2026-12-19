"""Optional untimed next-token comparison. Only report aggregate statistics."""

import json
import math
import random
from pathlib import Path


def workloads(original):
    if __package__:
        from .holdout import prompt
    else:
        from holdout import prompt
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("/models/float", local_files_only=True)
    # Use generated English maintenance records with a different grammar and seed.
    rows = []
    rng = random.Random(831497)
    for i in range(2400):
        kind = rng.choice(
            ("open", "accepted", "deferred", "closed", "queued", "blocked")
        )
        amount = rng.randrange(1250, 3482)
        region = rng.choice(("north", "west", "east", "south"))
        rows.append(f"INSERT INTO repairs VALUES ({i},'{region}',{amount},'{kind}');\n")
    query = tokenizer.encode(
        "\nWrite a SQL query that counts open repairs by region and orders the regions by total amount. Explain the query.\n",
        add_special_tokens=False,
    )
    content = tokenizer.encode("".join(rows), add_special_tokens=False)
    assert len(content) >= 32768
    return (
        ("archive", original),
        ("records", prompt(tokenizer)),
        ("sql", content[: 32768 - len(query)] + query),
    )


class Trace:
    def __init__(self):
        self.baseline = None
        self.tokens = []
        self.prompt_index = -1
        self.targets = None
        self.external = Path("/teacher").is_dir()

    def begin(self, arm):
        self.arm = arm
        self.ls = []
        if arm in ("frozen", "teacher"):
            self.prompt_index += 1
            self.tokens = []
            self.baseline = None
            path = Path("/reports/continuation-targets.json")
            if self.targets is None and path.exists():
                self.targets = json.loads(path.read_text())
            if self.external:
                import torch

                saved = torch.load(
                    f"/teacher/teacher-{self.prompt_index}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                self.baseline = saved["distribution"].cuda()
                self.tokens = list(saved["trajectory"].cuda().unbind())
                assert len(self.tokens) == 128
            if self.targets is not None:
                import torch

                target = torch.tensor(
                    self.targets[self.prompt_index], device="cuda", dtype=torch.long
                )
                assert target.numel() == 128
                if self.external:
                    assert torch.equal(target, torch.stack(self.tokens).reshape(-1))
                else:
                    self.tokens = list(target.unbind())

    def sample(self, logits, sampled, index):
        assert logits.ndim == 2 and logits.size(0) == 1 and logits.size(1) >= 100000
        self.ls.append(logits.detach().clone())
        if (
            self.arm in ("frozen", "teacher")
            and not self.external
            and self.targets is None
        ):
            self.tokens.append(sampled.detach().clone())
        return self.tokens[index].to(dtype=sampled.dtype).view_as(sampled)

    def finish(self):
        import torch

        if not self.ls:
            return {}
        assert len(self.ls) == 128 and len(self.tokens) == 128
        current = torch.cat(self.ls, dim=0).float().log_softmax(dim=1)
        self.ls.clear()
        if self.arm in ("frozen", "teacher") and not self.external:
            self.baseline = current
            if self.arm == "teacher" and torch.distributed.get_rank() == 0:
                path = Path(f"/reports/teacher-{self.prompt_index}.pt")
                assert not path.exists()
                torch.save(
                    {
                        "distribution": current.cpu(),
                        "trajectory": torch.stack(self.tokens).cpu(),
                    },
                    path,
                )
        ref = self.baseline
        assert ref is not None and current.shape == ref.shape
        # Mask padded vocabulary entries with zero reference probability.
        prob = ref.exp()
        dist = torch.where(prob > 0, prob * (ref - current), 0.0).sum(1)
        assert torch.isfinite(dist).all()
        top = ref.argmax(1)
        hit = top == current.argmax(1)
        diff = (prob - current.exp()).abs().sum(1) * 0.5
        extra = {}
        if self.targets is not None:
            ids = torch.stack(self.tokens).reshape(-1).long()
            nll = -current.gather(1, ids[:, None]).flatten()
            assert torch.isfinite(nll).all()
            # Avoid float64 reductions on the accelerator. Only 128 values
            # cross to the CPU, outside any latency measurement.
            scores = nll.float().cpu().tolist()
            correct = int((ids == current.argmax(1)).sum())
            loss = math.fsum(scores)
            if not (
                math.isfinite(loss)
                and loss >= 0
                and loss + 1e-3 >= (128 - correct) * math.log(2)
            ):
                raise ValueError("Invalid ground-truth negative log likelihood")
            extra = {
                "nll_sum": loss,
                "target_top1": correct,
            }
        return {
            **extra,
            "steps": len(top),
            "vocab": int(current.shape[1]),
            "top1_agree": int(hit.sum().item()),
            "first_top1": bool(hit[0].item()),
            "kl_first": dist[0].item(),
            "kl_mean": dist.mean().item(),
            "kl_max": dist.max().item(),
            "tv_mean": diff.mean().item(),
            "tv_first": diff[0].item(),
            "tv_max": diff.max().item(),
        }


def inject(path, with_source=False, teacher=False, extra=False, code=False):
    # Applied only to an exported, disposable benchmark copy. The timing runner
    # has none of these logit copies or comparisons.
    target = Path(path) / "bench_vllm_graph_32k.py"
    text = target.read_text()

    def replace(before, after):
        nonlocal text
        assert text.count(before) == 1, before
        text = text.replace(before, after)

    replace(
        "        self.original = runner._sample",
        "        from quality import Trace\n        self.trace=Trace()\n        self.original = runner._sample",
    )
    if teacher:
        replace(
            "    def flagos_begin_graph_request(self):",
            "    def flagos_begin_graph_request(self):\n        self.flagos_fixed_decode.trace.begin('teacher')",
        )
        replace(
            '            "replaced": self.flagos_fixed_decode.finish(),',
            '            "replaced": self.flagos_fixed_decode.finish(),\n            "distances": self.flagos_fixed_decode.trace.finish(),',
        )
    else:
        replace(
            "        pv_runtime.begin(arm)",
            "        pv_runtime.begin(arm)\n        self.flagos_fixed_decode.trace.begin(arm)",
        )
    replace(
        "        result = self.original(logits, spec_decode_metadata)",
        "        observed = logits.detach().clone() if self.index is not None else None\n        result = self.original(logits, spec_decode_metadata)",
    )
    replace(
        "self.tokens[sampled.dtype][self.index:self.index + 1].view_as(sampled)",
        "self.trace.sample(observed,sampled,self.index)",
    )
    if not teacher:
        replace(
            '            "pv_trial":',
            '            "distances": self.flagos_fixed_decode.trace.finish(),\n            "pv_trial":',
        )
    replace(
        '    if list(result.token_ids) != output:\n        raise RuntimeError("generated tokens differ from the fixed 910C trajectory")',
        "    assert len(result.token_ids) == OUTPUT_TOKENS",
    )
    replace(
        '        "output_token_sha256": OUTPUT_HASH,',
        '        "output_token_sha256": token_hash(result.token_ids),',
    )
    replace(
        '    for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):',
        """    from quality import workloads
    prompts=workloads(ids)
    if __PV_SOURCE_CHECK__:
        from holdout import source_tokens
        prompts=prompts+(("source",source_tokens()),)
    report["diagnostic_only"]="Greedy teacher trajectory, no latency measurements"
    report["quality_reference"]="bf16" if args.arm=="bf16" or os.path.isdir("/teacher") else "frozen"
    if __PV_EXTRA__:
        from holdout import validation_prompts
        prompts = validation_prompts()
    if __PV_CODE__:
        from holdout import code_prompts
        from pathlib import Path as CorpusPath
        corpus=code_prompts()
        prompts=[(name,q) for name,q,_ in corpus]
        path=CorpusPath("/reports/continuation-targets.json")
        with path.open("x") as target_file:
            json.dump([v for _,_,v in corpus],target_file)
        path.chmod(0o600)
        report["diagnostic_only"]="CPython held-out next tokens at 32K context, no latency measurements"
    for k in ("input_token_sha256","output_token_sha256"):
        report.pop(k,None)
    for stage, count in (("samples", args.repeats),):""",
    )
    if teacher:
        replace(
            "            sample = measure(engine, ids, output, sampler, index)",
            """            name,ids=prompts[index]
            sample=measure(engine,ids,output,sampler,index)
            sample["arm"]="teacher"
            sample["prompt"]=name
            sample["input_token_sha256"]=token_hash(ids)
            for k in METRICS:
                sample.pop(k,None)""",
        )
    else:
        replace(
            "            order=arms if index//len(arms)%2==0 else arms[::-1]",
            """            order=arms
            name,ids=prompts[index//len(arms)]""",
        )
    if not teacher:
        replace(
            '            sample["arm"]=arm',
            """            sample["arm"]=arm
            sample["prompt"]=name
            sample["input_token_sha256"]=token_hash(ids)
            for k in METRICS:
                sample.pop(k,None)
            if arm=="frozen":
                native_hash=sample["output_token_sha256"]
            assert native_hash==sample["output_token_sha256"]""",
        )
    a = text.index('    report["median"] =' if teacher else '    report["arm_medians"]')
    b = text.index("    if trace_after:", a)
    text = text[:a] + text[b:]
    replace(
        'print("FLAGOS_GRAPH_RESULT", json.dumps(report["median"]), flush=True)',
        'print("QUALITY",report["diagnostic_only"],flush=True)',
    )
    assert text.count("__PV_SOURCE_CHECK__") == 1
    assert text.count("__PV_EXTRA__") == 1
    assert text.count("__PV_CODE__") == 1
    text = text.replace("__PV_CODE__", str(code))
    text = text.replace("__PV_EXTRA__", str(extra))
    target.write_text(text.replace("__PV_SOURCE_CHECK__", str(with_source)))
