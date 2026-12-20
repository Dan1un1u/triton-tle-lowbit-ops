"""Device-free checks for an auxiliary evaluation with an unchanged PV kernel."""

import runpy
import tempfile
import unittest
from pathlib import Path

from prepare_short_qa import fill, squad
from short_answer import benchmark_score, canonical, token_f1


class Tokenizer:
    def token_to_id(self, token):
        assert token == "<|im_end|>"
        return 99

    def decode(self, ids, **kwargs):
        return " ".join(
            {0: "no", 1: "not", 2: "the", 3: "cat", 4: "dog"}[i] for i in ids
        )


class ShortTests(unittest.TestCase):
    def test_score(self):
        def grade(ids, gold):
            return benchmark_score(Tokenizer(), ids + [99] * (128 - len(ids)), gold)

        self.assertFalse(grade([1], ["no"])["correct"])
        self.assertEqual(grade([1], ["no"])["token_f1"], 0)
        self.assertTrue(grade([2, 3, 99, 4], ["red", "Cat!"])["correct"])
        self.assertEqual(grade([99, 4], ["dog"])["response_tokens"], 0)
        self.assertFalse(grade([3, 4], ["cat"])["correct"])
        self.assertAlmostEqual(grade([3, 4], ["cat"])["token_f1"], 2 / 3)
        self.assertEqual(canonical("RED, a cat!"), "red cat")
        self.assertEqual(token_f1("red red", "red blue"), 0.5)
        self.assertEqual(token_f1("yes not", "yes"), 0)
        with self.assertRaises(AssertionError):
            benchmark_score(Tokenizer(), [1], ["a"])

    def test_token_budget(self):
        texts = {i: (str(i), "fake") for i in range(40)}
        enc = {i: [i] * 1024 for i in texts}
        enc[1] = [1] * 1001
        inp, starts, n = fill(texts, enc, [62, 63], [60], "abc", [0, 1, 3])
        self.assertEqual(len(inp), 32768)
        self.assertGreaterEqual(n, 31)
        self.assertEqual(inp[:2], [62, 63])
        self.assertEqual(inp[-1], 60)
        self.assertEqual(sorted(inp[j] for j in starts), [0, 1, 3])
        for j in starts:
            codes = enc[inp[j]]
            self.assertEqual(inp[j : j + len(codes)], codes)
        self.assertEqual(inp, fill(texts, enc, [62, 63], [60], "abc", [0, 1, 3])[0])
        self.assertNotEqual(inp, fill(texts, enc, [62, 63], [60], "def", [0, 1, 3])[0])

    def test_sampling(self):
        cases = [
            {
                "id": "a",
                "question": "q",
                "answers": [{"text": "answer"}],
                "is_impossible": False,
            },
            {
                "id": "b",
                "question": "q2",
                "answers": [{"text": "passage"}],
                "is_impossible": False,
            },
            {"id": "c", "question": "q3", "answers": [], "is_impossible": True},
        ]
        p = {"context": "passage answer", "qas": cases}
        records = {"data": [{"title": "One", "paragraphs": [p, p]}]}
        orig = squad(records)
        self.assertEqual(len(orig[1]), 1)
        self.assertIn(orig[1][0][0], "ab")
        cases.reverse()
        self.assertEqual(squad(records), orig)

    def test_stage(self):
        import stage_short_qa
        from stage_short_qa import stage

        if not (
            Path(stage_short_qa.__file__).resolve().parent / "paired_tasks.py"
        ).is_file():
            self.skipTest("Needs a complete checkout")
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "short"
            stage(dst)
            adapter = dst / "paired_tasks.py"
            result = runpy.run_path(str(adapter))
            self.assertTrue(
                result["benchmark_score"](Tokenizer(), [2, 3] + [99] * 126, ["cat"])[
                    "correct"
                ]
            )
            self.assertNotIn("prepare_longbench", adapter.read_text(encoding="utf8"))
            self.assertNotIn(
                "prepare_longbench",
                (dst / "float_control.py").read_text(encoding="utf8"),
            )
            with self.assertRaises(FileExistsError):
                stage(dst)


if __name__ == "__main__":
    unittest.main()
