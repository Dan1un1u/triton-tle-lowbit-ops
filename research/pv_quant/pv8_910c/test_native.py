"""Checks for the footprint of the independent W8A8 control."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import native_audit
import stage_native


class NativeTests(unittest.TestCase):
    def test_answer_transitions(self):
        hit, miss, empty = [1, 0], [0, 0], [0, 1]
        data = [
            ("a", "A", [hit, hit, miss, empty]),
            ("a", "B", [miss, miss, hit, hit]),
            ("a", "C", [miss, empty, hit, hit]),
        ]
        x = native_audit.changes(data)["mixed-native"]
        self.assertEqual(x["counts"], [[0, 0, 1], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(x["both_parsed_net"], 1)
        self.assertEqual(x["one_unparsed_net"], 0)
        with self.assertRaises(AssertionError):
            native_audit.changes([("a", "A", [hit, hit, [1, 1], empty])])

    def test_generated_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "copy"
            expected = native_audit.worker("long")
            self.assertEqual(stage_native.stage(native_audit.BASE, root, "long"), expected)
            files = {p.name for p in root.iterdir()}
            self.assertEqual(
                files, {"native_w8.py", "prepare_longbench.py", "live.py", "paired_tasks.py"}
            )
            text = (root / "native_w8.py").read_text()
            self.assertIn('setup(\n        "w8a8"', text)
            self.assertIn("FLAGOS_DECODE_ARM=w8a8", text)
            self.assertIn("FLAGOS_DECODE_PREFIX", text)
            self.assertNotIn("import live_probe", text)
            with self.assertRaises(FileExistsError):
                stage_native.stage(native_audit.BASE, root, "long")

    def test_inputs(self):
        self.assertEqual(len({native_audit.worker(t) for t in stage_native.PINS}), 3)
        with self.assertRaises(AssertionError):
            stage_native.code(native_audit.BASE, "short")

    def test_prompt_id(self):
        row = {"id": "foo", "input_sha": "a" * 64}
        orig = native_audit.item_id(row, "short")
        self.assertNotEqual(orig, native_audit.item_id(row | {"input_sha": "b" * 64}, "short"))
        self.assertEqual(len(orig), 20)
        self.assertEqual(native_audit.item_id(row, "lookup"), "foo")

    def test_paired_intervals(self):
        data = []
        for i in range(6):
            data.append(("squad", str(i // 2), [[1, 1.0], [0, 0.5], [1, 1.0], [1, 1.0]]))
        for i in range(6):
            data.append(("hotpot", str(i), [[0, 0.0], [1, 1.0], [0, 0.5], [0, 0.5]]))
        result = native_audit.stats(data)
        self.assertEqual(result["means"]["native"], [0.5, 0.75])
        self.assertEqual(result["pairs"]["mixed-c8"]["delta"], [0.0, 0.0])
        self.assertEqual(result["pairs"]["native-bf16"]["delta"], [0.0, 0.25])
        np.testing.assert_allclose(
            result["pairs"]["native-bf16"]["interval"], [[0.0, 0.25], [0.0, 0.25]]
        )
        self.assertEqual(result["pairs"]["c8-native"]["losses"], 6)
        self.assertEqual(result["pairs"]["c8-native"]["gains"], 6)


if __name__ == "__main__":
    unittest.main()
