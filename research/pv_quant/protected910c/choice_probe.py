"""Format-controlled next-token check on the unchanged 32K multiple-choice prompts.

Every model sees the same five answer-prefix tokens. No gold letter, candidate
order, or question identifier is sent to this hook. Keep the free responses as
the primary downstream result.
"""

import math
import shutil

PREFIX = "The correct answer is ("
START = [785, 4396, 4226, 374, 320]
OPTIONS = [32, 33, 34, 35]
LABELS = "ABCD"
TAG = "fixed-five-option-scores-v1"


def verify_tokenizer(tok):
    assert tok.encode(PREFIX, add_special_tokens=False) == START
    for letter, token in zip(LABELS, OPTIONS):
        assert tok.encode(letter, add_special_tokens=False) == [token]
        assert tok.decode(START + [token]) == PREFIX + letter


class Prefix:
    def __init__(self, runner, rank):
        from fixed_decode_tokens import FixedDecodeTokens

        # Only the first five are ever read. Later steps call the original sampler.
        self.replay = FixedDecodeTokens(runner, START + [0] * (128 - len(START)))
        self.rank = rank
        self.calls = 0
        self.scores = None
        self.replay.begin()

    def __call__(self, logits, spec_decode_metadata):
        k = self.calls
        self.calls += 1
        if k < len(START):
            return self.replay(logits, spec_decode_metadata)
        if k == len(START) and self.rank == 0:
            assert (
                self.scores is None
                and logits.ndim == 2
                and logits.shape[0] == 1
                and logits.numel() > 100000
            )
            self.scores = logits[0].detach().clone()
        return self.replay.original(logits, spec_decode_metadata)

    def finish(self, runner):
        assert runner._sample is self and self.calls == 128
        runner._sample = self.replay.original
        n = self.replay.finish()
        assert n == len(START)
        detail = {"rank": self.rank, "n": n, "calls": self.calls}
        if self.rank == 0:
            y = self.scores.cpu().double()
            subset = y[OPTIONS]
            assert subset.isfinite().all()
            detail.update(
                scores=subset.tolist(),
                logsum=float(y.logsumexp(0)),
                top=int(y.argmax()),
            )
        else:
            assert self.scores is None
        return detail


def start(engine, tok):
    verify_tokenizer(tok)
    ranks = engine.collective_rpc("flagos_choice_start", timeout=60)
    assert sorted(ranks) == [0, 1]


def finish(engine, generated):
    rows = sorted(
        engine.collective_rpc("flagos_choice_finish", timeout=60),
        key=lambda x: x["rank"],
    )
    assert [x["rank"] for x in rows] == [0, 1]
    assert len(generated) == 128 and list(generated[: len(START)]) == START
    assert all(x["calls"] == 128 and x["n"] == len(START) for x in rows)
    return {
        "prefix": list(generated[: len(START)]),
        "injected": [x["n"] for x in rows],
        "sampled": int(generated[len(START)]),
        "top": rows[0]["top"],
        "scores": rows[0]["scores"],
        "logsum": rows[0]["logsum"],
    }


METHODS = """
    def flagos_choice_start(self):
        from choice_probe import Prefix
        assert not isinstance(self.model_runner._sample,Prefix)
        self.model_runner._sample=Prefix(self.model_runner,self.rank)
        return self.rank

    def flagos_choice_finish(self):
        return self.model_runner._sample.finish(self.model_runner)
"""


def deploy(stage):
    shutil.copyfile(__file__, stage / "choice_probe.py")


def bf_phase(code):
    def once(text, before, after):
        assert text.count(before) == 1, before
        return text.replace(before, after)

    code = once(
        code, "Natural greedy BF16 control. No token injection. Not a latency run.", TAG
    )
    code = once(code, "    for case,tok,", "    import choice_probe\n    for case,tok,")
    code = once(
        code,
        "        row,generated = request(engine, prompt,",
        """        choice_probe.start(engine,tok)
        row,generated = request(engine, prompt,""",
    )
    return once(
        code,
        '        report["retrieval"].append(result)',
        """        result["bf16"]["choice"]=choice_probe.finish(engine,generated)
        report["retrieval"].append(result)""",
    )


def patch(m, stage, bench):
    deploy(stage)
    m.replace_once(
        bench,
        "    def flagos_get_pv(self):",
        METHODS + "\n    def flagos_get_pv(self):",
    )
    m.replace_once(
        bench,
        "LongBench v2 32K subset, greedy decode. No forced tokens. No timing.",
        TAG,
    )
    m.replace_once(
        bench,
        "        from recall import input_rows, score",
        "        from recall import input_rows, score\n        import choice_probe",
    )
    m.replace_once(
        bench,
        "                sample = run(candidate,label)",
        "                choice_probe.start(engine,tok)\n                sample = run(candidate,label)",
    )
    m.replace_once(
        bench,
        "            report['retrieval'].append(result)",
        """                result[mode]["choice"]=choice_probe.finish(engine,generated)
            report['retrieval'].append(result)""",
    )


def measure(obs, gold):
    assert obs["prefix"] == START and obs["injected"] == [len(START), len(START)]
    s = obs["scores"]
    assert len(s) == 4 and all(map(math.isfinite, s))
    top = max(range(4), key=lambda k: s[k])
    peak = s[top]
    count = sum(math.exp(x - peak) for x in s)
    norm = peak + math.log(count)
    assert math.isfinite(obs["logsum"]) and norm <= obs["logsum"] + 1e-7
    target = LABELS.index(gold)
    return {
        "pick": LABELS[top],
        "hit": int(target == top),
        "ties": int(s.count(peak) > 1),
        "free": int(obs["sampled"] in OPTIONS),
        "free_correct": int(obs["sampled"] == OPTIONS[target]),
        "sampler_matches": int(obs["sampled"] == obs["top"]),
        "mass": math.exp(norm - obs["logsum"]),
        "nll": norm - s[target],
        "p": [math.exp(x - norm) for x in s],
    }


def summary(bf, other, manifest):
    from statistics import fmean

    import audit

    assert bf["diagnostic"] == other["diagnostic"] == TAG
    assert other["pv"]["choice_probe"] and other["pv"]["outer_eight"]
    assert not other["pv"].get("guard_grid")
    # Greedy format extraction after the injected prefix is diagnostic only.
    raw = audit.qa_results(bf, [other], manifest)
    by_name = {mode: [] for mode in ("bf16", "frozen", "inner16", "int8", "guard")}
    for i, key in enumerate(manifest["rows"]):
        left = bf["retrieval"][i]
        right = other["retrieval"][i]
        assert left["case"] == right["case"] == i
        for name, seq in by_name.items():
            x = (left if name == "bf16" else right)[name]["choice"]
            seq.append(measure(x, key["gold"]))
    result = {"protocol": TAG, "n": raw["n"], "compared": {}}
    for k, seq in by_name.items():
        result[k] = {
            "parsed_with_prefix": raw[k],
            "forced_choice_correct": sum(x["hit"] for x in seq),
            "forced_choice_pct": 100 * fmean(x["hit"] for x in seq),
            "unrestricted_letter": sum(x["free"] for x in seq),
            "unrestricted_correct": sum(x["free_correct"] for x in seq),
            "ties": sum(x["ties"] for x in seq),
            "sampler_matches_logit_argmax": sum(x["sampler_matches"] for x in seq),
            "choice_probability": fmean(x["mass"] for x in seq),
            "choice_nll": fmean(x["nll"] for x in seq),
        }
    for a, b in (
        ("guard", "frozen"),
        ("guard", "bf16"),
        ("guard", "int8"),
        ("guard", "inner16"),
        ("frozen", "bf16"),
    ):
        x, y = by_name[a], by_name[b]

        def paired(name, scale=1, x=x, y=y):
            return audit.paired(
                [z[name] * scale for z in x], [z[name] * scale for z in y], stat=fmean
            )

        result["compared"][a + "_minus_" + b] = {
            "option_change": sum(p["pick"] != q["pick"] for p, q in zip(x, y)),
            "accuracy_pp": paired("hit", 100),
            "nll": paired("nll"),
            "tv": fmean(
                sum(abs(i - j) for i, j in zip(p["p"], q["p"])) / 2
                for p, q in zip(x, y)
            ),
        }
    return result
