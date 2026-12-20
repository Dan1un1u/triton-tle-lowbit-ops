"""Offline controls for the two post-hoc scoring protocols."""

from copy import deepcopy
from unittest import TestCase

import choice_study
import length_study
import live
from response_audit import TRACE, choice_row, choice_summary, length_row, length_summary


class TestResponse(TestCase):
    def test_generate_no_label(self):
        for method in (choice_study.phase, length_study.task_phase):
            task = method(live.TASK_PHASE)
            compiled = "def main():\n    if True:\n" + task
            compile(compiled, "worker", "exec")
            assert "pv-shadow-task" not in task
            assert 'target=case.pop("answer")' in task
            assert "entry=run(candidate,label)" in task
            assert "validate(name)" in task
            before = task[
                task.index('target=case.pop("answer")')
                + len('target=case.pop("answer")') : task.index(
                    "entry=run(candidate,label)"
                )
            ]
            assert "target" not in before

    def test_length_recovers_and_abstains(self):
        class Tokenizer:
            def token_to_id(self, text):
                self.assertion = text == "<|im_end|>"
                return -1

            def decode(self, ids, *, skip_special_tokens):
                assert self.assertion and not skip_special_tokens and -1 not in ids
                return "The correct answer is (D)" if len(ids) > 170 else "unanswered"

        def one(hits, eos):
            ids = [0] * 512
            if eos < 512:
                ids[eos] = -1
            cuts = length_study.scores(Tokenizer(), ids, "D")
            return {
                **cuts["512"],
                "cuts": cuts,
                "replays": [511, 511],
                "trace": TRACE,
                "hits": [hits] * 2,
            }

        raw = {"frozen": one(0, 130), "int8": one(144, 182)}
        original = one(0, 51)
        row = {"item": "a"}
        length_row(row, raw, original)
        out = length_summary([row])
        assert out["128"]["arms"]["pv8"]["correct"] == 0
        assert out["256"]["arms"]["pv8"]["recovered_correct"] == 1
        assert out["512"]["c8"]["wins"] == 1
        assert out["512"]["arms"]["bf16"]["correct"] == 0
        tampered = deepcopy(raw)
        tampered["int8"]["trace"] = [[0, 48 * 8 * 511, 511], [1, 48 * 8 * 510, 511]]
        with self.assertRaises(AssertionError):
            length_row({}, tampered, original)
        tampered = deepcopy(raw)
        tampered["frozen"]["cuts"]["128"]["response_tokens"] = 58
        with self.assertRaises(AssertionError):
            length_row({}, tampered, original)

    def test_abc_rank_consistency_and_pairing(self):
        stem = [785, 4396, 4226, 374, 320]

        def sim(hits, z):
            i = z.index(max(z))
            data = [z, 0.99, 32 + i]
            obs = choice_study.check(stem, stem + [32 + i], [[0, data], [1, data]], "C")
            return {**obs, "replays": [5, 5], "hits": [hits] * 2}

        w = {"frozen": sim(0, [1, 0, 0, 0]), "int8": sim(144, [0, 0, 1, 0])}
        b = sim(0, [0, 0, 1, 0])
        row = {"item": "b"}
        choice_row(row, w, b)
        out = choice_summary([row])
        assert out["c8"]["wins"] == 1 and out["bf16"]["wins"] == 0
        assert out["bf16"]["mean_tv"] == 0
        assert out["arms"]["pv8"]["mean_p"] > out["arms"]["c8"]["mean_p"]
        invalid = deepcopy(w)
        invalid["int8"]["target_p"] = 0.999
        with self.assertRaises(AssertionError):
            choice_row({}, invalid, b)
        with self.assertRaises(AssertionError):
            choice_study.check(
                stem, stem + [32], [[0, [[0, 0, 1, 0], 0.99, 34]], [1, None]], "A"
            )
