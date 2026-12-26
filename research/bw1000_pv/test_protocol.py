"""Offline protocol tests. Run with Python 3.10+ from this directory."""

import json
import unittest
from pathlib import Path

from risk import report, target
from runner import REPLAY, SHELL_HASH, sha
from stage import verify

EVIDENCE = Path(__file__).resolve().parent / "evidence"


class Protocol(unittest.TestCase):
    def test_handoff_lock(self):
        self.assertEqual(sha(REPLAY), SHELL_HASH)

    def test_risk(self):
        data = report(json.loads((EVIDENCE / "survey.json").read_bytes()))
        self.assertEqual(data["positions_per_head"], 64)
        self.assertEqual(
            [sum(bool(target(l, n)) for l in range(48)) for n in (16384, 24576, 32768)], [42, 47, 47]
        )
        for v in data["chunks"].values():
            w = v["window"]
            self.assertGreater(w["128-0"]["l2"], 0.02)
            self.assertLess(w["128-256"]["max"], 0.01)
            self.assertLess(w["128-T150"]["l2"], w["128-256"]["l2"])

    def test_matrix_layout(self):
        for which in ("K", "V"):
            pos = []
            for h in range(4):
                for slot in range(64):
                    for d in range(128):
                        if which == "K":
                            x = (
                                (slot // 16 * 16 + d // 8) * 128
                                + (slot % 4 * 4 + slot % 16 // 4) * 8
                                + d % 8
                            )
                        else:
                            x = (
                                (slot // 16 * 8 + d // 16) * 256
                                + (slot % 16 // 4 * 16 + d % 16) * 4
                                + slot % 4
                            )
                        pos.append(h * 8192 + x)
            self.assertEqual(sorted(pos), list(range(32768)))

    def test_audit_detects_shortcuts(self):
        row = {
            "audit": {
                "graph_replays": 127,
                "frozen_output_steps": 0,
                "scheduled_items": [8192] * 4 + [1] * 127,
            }
        }
        run = dict(
            complete=True,
            case_set="5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714",
            input_tokens=32768,
            output_tokens=128,
            natural=True,
            sampling=dict(temperature=0.0, min_tokens=0, max_tokens=128, ignore_eos=True),
            graph_mode="FULL_DECODE_ONLY",
            pages=520,
            chunk=8192,
            dispatch={"visible_devices": 1},
            arm="bf16",
            aiter_prefill=192,
            aiter_graph={"1": 48},
            warmup=[row],
            samples=[row] * 64,
            shards=[0],
        )
        verify(run)
        for k, v in (("graph_replays", 126), ("frozen_output_steps", 128), ("scheduled_items", [32768])):
            bad = dict(run, samples=[dict(audit=dict(row["audit"], **{k: v}))] + run["samples"][1:])
            with self.assertRaises(AssertionError):
                verify(bad)
        with self.assertRaises(AssertionError):
            verify(dict(run, aiter_prefill=0))


if __name__ == "__main__":
    unittest.main()
