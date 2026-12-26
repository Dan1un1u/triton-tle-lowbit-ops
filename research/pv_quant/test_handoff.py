"""CPU checks for the full_block127 development and replay entry points."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import handoff
import stage_audit as audit


class TestHandoff(unittest.TestCase):
    def test_board(self):
        sample = "0, 68, 0\n1, 513, 0\n2, 68, 1\n3, 68, 0\n8, 68, 0\n9, 68, 0"
        self.assertEqual(handoff.board_pair(sample, None), "8,9")
        self.assertEqual(handoff.board_pair(sample, 4), "8,9")
        for board in [0, 1, 2]:
            with self.assertRaises(SystemExit):
                handoff.board_pair(sample, board)

    def test_pinned_and_local(self):
        from types import SimpleNamespace

        args = SimpleNamespace(only="tail")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, pinned = handoff.build(root, "block", os.environ.copy(), args)
            location = reference / "research/pv_quant"
            fixture = root / "dev"
            fixture.mkdir()
            with patch.object(handoff, "HERE", location):
                with self.assertRaisesRegex(SystemExit, "No candidate change"):
                    handoff.build(fixture, "candidate", os.environ.copy(), args)
                with (location / "pv_policy.py").open("a") as f:
                    f.write('\nPLANS["s127"] = PLANS["s127"]._replace(suffix=4)\n')
                other = root / "other"
                other.mkdir()
                _, info = handoff.build(other, "candidate", os.environ.copy(), args)
            self.assertEqual(info["changed"], ["pv_policy.py"])
            self.assertNotEqual(
                info["source"]["pv_policy"], pinned["source"]["pv_policy"]
            )
            self.assertEqual(info["hits"], audit.HITS)

    def test_elf_validation(self):
        def obj(text):
            return {"sections": {".text": text}}

        mixed = "full_block127_32768_torch.bfloat16_s127"
        fast = "full_block127_32768_torch.bfloat16_fast"

        def worker(rank):
            return {
                "rank": rank,
                "pv_trial": {
                    "physical": {"s127_32768": 47, "fast_32768": 1},
                    "kernels": {mixed: obj("M"), fast: obj(str(rank))},
                },
            }

        sample = {"workers": [worker(0), worker(1)]}
        tails = [{"kernel": mixed, "compiled": obj("M")}]
        handoff.audit_kernels([sample, sample], tails)
        broken = copy.deepcopy(sample)
        broken["workers"][1]["pv_trial"]["kernels"][mixed] = obj("different")
        with self.assertRaises(AssertionError):
            handoff.audit_kernels([broken], [])
        with self.assertRaises(AssertionError):
            handoff.audit_kernels(
                [sample], [{"kernel": mixed, "compiled": obj("other")}]
            )
        broken = copy.deepcopy(sample)
        broken["workers"][1]["pv_trial"]["kernels"][fast] = obj("changed")
        with self.assertRaises(AssertionError):
            handoff.audit_kernels([sample, broken], tails)

    def test_groups_do_not_pin_board(self):
        saved = json.loads((handoff.HERE / "stage_pairs.json").read_bytes())
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for shard in range(6):
                p = Path(temp) / str(shard)
                p.mkdir()
                paths.append(p)
                rows = saved[shard * 64 : shard * 64 + 64]
                meta = {
                    "shard": shard,
                    "order": rows[0]["order"],
                    "mode": "reproduce",
                    "devices": "8,9",
                    "samples": 64,
                    "only": "model",
                }
                handoff.save(p / "manifest.json", meta)
                handoff.save(
                    p / "rows.json",
                    {a: [r["values"][a] for r in rows] for a in audit.ARMS},
                )

            def read(folder, shard, arm):
                return json.loads((folder / "rows.json").read_bytes())[arm]

            with patch.object(audit, "audit", read):
                data = audit.combine(paths[::-1])
                self.assertEqual(len(data), 384)
                self.assertEqual({r["board"] for r in data}, {4})
                with self.assertRaises(AssertionError):
                    audit.combine([paths[0]] * 6)
                sample = json.loads((paths[0] / "rows.json").read_bytes())
                sample["native"][0]["input_hash"] = "wrong"
                handoff.save(paths[0] / "rows.json", sample)
                with self.assertRaises(AssertionError):
                    audit.combine(paths)


if __name__ == "__main__":
    unittest.main()
