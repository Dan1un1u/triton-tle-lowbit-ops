"""Post-hoc choice diagnostic. Feed back only the common response stem.

This protocol never supplies a correct answer to a worker or alters the 32K
input. Replaying the same five answer-format tokens separates ABCD preference
from free-form generation. All requests go through the graph-enabled serving
path. Neither these lengths nor their timings belong to the speed benchmark.
"""

import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STEM = "The correct answer is ("
OPTIONS = "ABCD"


def stem_ids(tok):
    stem = tok.encode(STEM, add_special_tokens=False).ids
    assert len(stem) == 5 and tok.decode(stem) == STEM
    # Force only this prefix. There is no token containing a possible choice.
    for i, k in enumerate(OPTIONS):
        assert tok.encode(k, add_special_tokens=False).ids == [32 + i]
        assert tok.decode(stem + [32 + i]) == STEM + k
    return stem


class ChoiceTap:
    """Wrap sampling between begin/end only. Every other call passes through."""

    def __init__(self, runner, stem):
        import torch

        assert len(stem) == 5
        self.old = runner._sample
        self.prefix = {
            dtype: torch.tensor(stem, dtype=dtype, device=runner.device).view(-1, 1, 1)
            for dtype in (torch.int32, torch.int64)
        }
        self.i = 0
        self.options = None

    def __call__(self, logits, spec_decode_metadata):
        assert spec_decode_metadata is None and self.i < 6
        if self.i == 5:
            assert (
                logits.ndim == 2 and logits.shape[0] == 1 and logits.shape[1] > 100000
            )
            self.options = logits[0].detach().clone()
        out = self.old(logits, spec_decode_metadata)
        ids = out.sampled_token_ids
        assert ids.shape == (1, 1) and out.logprobs_tensors is None
        if self.i < 5:
            out.sampled_token_ids = self.prefix[ids.dtype][self.i]
        self.i += 1
        return out

    def summary(self):
        assert self.i in (0, 6)
        if self.i == 0:
            return None
        logits = self.options.cpu().double()
        z = logits[32:36]
        assert z.isfinite().all()
        mass = z.logsumexp(0).sub(logits.logsumexp(0)).exp().item()
        assert math.isfinite(mass) and 0 < mass <= 1 + 1e-10
        return [z.tolist(), mass, int(logits.argmax())]


METHODS = """
    def flagos_stem_begin(self, stem):
        from choice_study import ChoiceTap
        runner = self.model_runner
        assert not hasattr(self, "flagos_choice_tap")
        runner._sample = self.flagos_choice_tap = ChoiceTap(runner, stem)
        return self.rank

    def flagos_stem_end(self):
        probe = self.flagos_choice_tap
        assert self.model_runner._sample is probe
        self.model_runner._sample = probe.old
        del self.flagos_choice_tap
        return [self.rank,probe.summary()]

"""


def start(engine, stem):
    order = engine.collective_rpc("flagos_stem_begin", timeout=60, args=(stem,))
    assert sorted(order) == [0, 1]


def finish(engine):
    res = sorted(engine.collective_rpc("flagos_stem_end", timeout=60))
    assert [r[0] for r in res] == [0, 1]
    return res


def check(stem, got, raw, answer):
    assert len(got) == 6 and list(got[:5]) == stem
    parts = [r[1] for r in raw if r[1] is not None]
    assert parts and len(parts) <= 2
    # The two workers of a TP request, when both participate, must agree.
    assert all(v == parts[0] for v in parts)
    z, mass, top = parts[0]
    assert top == got[5]
    assert len(z) == 4 and all(math.isfinite(v) for v in z)
    s = [math.exp(t - max(z)) for t in z]
    p = [u / sum(s) for u in s]
    arg = max(range(4), key=p.__getitem__)
    best = OPTIONS[arg]
    if 32 <= top < 36:
        assert 32 + arg == top
    assert answer in OPTIONS
    return {
        "probs": p,
        "mass": mass,
        "top_is_letter": 32 <= top < 36,
        "choice": best,
        "correct": best == answer,
        "target_p": p[OPTIONS.index(answer)],
        "tie": p.count(max(p)) > 1,
        "match": [r[1] is not None for r in raw],
    }


def stage_worker(m, stage):
    from length_study import PINNED

    e = stage / "e2e_bench_common.py"
    assert not e.is_symlink() and m.digest(e) == PINNED[e.name]
    shutil.copyfile(HERE / "choice_study.py", stage / "choice_study.py")
    m.replace_once(
        e,
        "def request(engine, ids, sampler, arm, round_id):",
        """def request(engine, ids, sampler, arm, round_id):
    OUTPUT_TOKENS = sampler.max_tokens
    assert OUTPUT_TOKENS in (6,128)""",
    )


def phase(task):
    from length_study import change

    a = task.index("                if long_rows is not None:\n")
    b = task.index('                report["tasks"].append(case)', a)
    task = task[:a] + task[b:]
    task = change(
        task,
        '            report["tasks"]=[]',
        """            report["tasks"]=[]
            from choice_study import stem_ids, start as tap_start, finish as tap_finish, check as tap_check
            from vllm import SamplingParams
            stem=stem_ids(tok)
            report["stem_check"]=[len(stem),6]
            sampler=SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)""",
    )
    task = change(
        task,
        "                    entry=run(candidate,label)",
        """                    tap_start(engine,stem)
                    entry=run(candidate,label)
                    observed=tap_finish(engine)""",
    )
    task = change(task, "calls==[127,127]", "calls==[5,5]")
    task = change(task, "len(got)==OUTPUT_TOKENS", "len(got)==6")
    return change(
        task,
        "(benchmark_score if long_rows is not None else score)(tok,got,target)",
        "tap_check(stem,got,observed,target)",
    )


def w8():
    import live

    if "--longbench" not in sys.argv or "--natural" not in sys.argv:
        raise SystemExit("Use only with --longbench BLOCK --natural")
    original = live.patch

    def patched(m, stage, args, cfg):
        assert not args.rounds and not args.teacher and not args.capture
        original(m, stage, args, cfg)
        stage_worker(m, stage)

    live.patch = patched
    live.METHODS += METHODS
    live.TASK_PHASE = phase(live.TASK_PHASE)
    live.main()


def bf16():
    import textwrap

    import float_control
    from live import SOURCE, original

    if "--source" in sys.argv or "--only" not in sys.argv:
        raise SystemExit("Use pinned source with --only blockNN.json")

    def copy(src, dst, *args, **kwargs):
        result = shutil.copyfile(src, dst, *args, **kwargs)
        if Path(src) != HERE / "float_control.py":
            return result
        f = Path(dst)
        m = original(SOURCE)
        stage_worker(m, f.parent)
        key = "        def pv_metrics(self):"
        m.replace_once(f, key, textwrap.indent(METHODS, "    ") + key)
        m.replace_once(
            f,
            "assert counts == [127, 127]",
            "assert counts == [sampler.max_tokens-1]*2",
        )
        m.replace_once(
            f,
            '    for block in data["batches"]:',
            """    from choice_study import stem_ids,start,finish,check
    from vllm import SamplingParams
    stem=stem_ids(token)
    data["stem_check"]=[len(stem),6]
    sampler=SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    for block in data["batches"]:""",
        )
        m.replace_once(
            f,
            "            row, answer = request(",
            "            start(engine,stem)\n            row, answer = request(",
        )
        m.replace_once(
            f,
            '            result = benchmark_score(token, answer, record.pop("answer"))',
            """            observed=finish(engine)
            result = check(stem,answer,observed,record.pop("answer"))""",
        )
        compile(f.read_text(), str(f), "exec")
        return result

    float_control.shutil = SimpleNamespace(copyfile=copy, copytree=shutil.copytree)
    try:
        float_control.host()
    finally:
        float_control.shutil = shutil


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:2] == ["--float"]:
        del sys.argv[1]
        bf16()
    else:
        w8()
