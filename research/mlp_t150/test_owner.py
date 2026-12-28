"""Host-only interface regression checks. Run with python3 -B test_owner.py."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import owner


def record(arm, rank_kernel="live", shard=0, devices="4,5", sample=0):
    population = json.loads(
        (owner.HERE.parent / "pv_quant/stage_pairs.json").read_bytes()
    )
    row = population[sample]["values"]["block"]
    jit = dict(
        name=rank_kernel, sections={"text": "abc"}, first_warmup=1, graph_capture=0
    )
    return dict(
        arm=arm,
        rows=[row],
        action="model",
        devices=devices,
        shard=shard,
        revision=owner.PIN,
        files={},
        inputs="paired",
        ranks={r: dict(loaded={}, jit=[jit]) for r in ("0", "1")},
    )


class OwnerChecks(unittest.TestCase):
    def test_idle_board(self):
        state = "0, 64, 0\n1, 64, 0\n2, 64, 1\n3, 0, 0\n4, 68, 0\n5, 0, 0"
        self.assertEqual(owner.idle_pairs(state, {0}), [2])
        self.assertEqual(owner.idle_pairs(state, {0, 5}), [])

    @unittest.skipUnless(owner.os.name == "posix", "server host lock")
    def test_lock(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(
            owner.os.environ, FLAGOS_T150_ROOT=d
        ), patch.object(
            owner.subprocess, "check_output", return_value="4, 0, 0\n5, 0, 0"
        ), patch.object(owner, "active_devices", return_value=set()):
            with owner.reserve(None) as board:
                self.assertEqual(board, 2)
                with self.assertRaises(SystemExit), owner.reserve(board):
                    pass
            with owner.reserve(2) as board:
                self.assertEqual(board, 2)

    def test_changed_symbol_and_paired_inputs(self):
        a = record("x4", "old")
        b = record("candidate", "new")
        report = owner.compare([b, a])
        self.assertEqual(
            report["changed_kernels"], {r: ["new", "old"] for r in ("0", "1")}
        )
        for edit in (
            dict(devices="6,7"),
            dict(shard=1),
            dict(inputs="different"),
            dict(rows=[]),
            dict(ranks={"0": b["ranks"]["0"]}),
        ):
            with self.assertRaises(ValueError):
                owner.compare([a, {**b, **edit}])

    def test_aggregate_different_free_boards(self):
        def run(paths):
            with contextlib.redirect_stdout(io.StringIO()):
                return owner.aggregate(paths)

        with tempfile.TemporaryDirectory() as d:
            files = []
            for shard, devices in enumerate(("0,1", "8,9")):
                items = [
                    record(k, shard=shard, devices=devices, sample=shard)
                    for k in ("x4", "candidate")
                ]
                p = Path(d) / str(shard)
                p.write_text(json.dumps(dict(records=items)))
                files.append(p)
            self.assertFalse(run(files)["complete"])
            with self.assertRaises(ValueError):
                run(files + files)
            items[1]["codec"] = "changed"
            p.write_text(json.dumps(dict(records=items)))
            with self.assertRaises(ValueError):
                run(files)

    def test_attention_boundary(self):
        a, b = record("x4"), record("candidate")
        for arm in [a, b]:
            arm.update(
                action="tail",
                source={},
                tails=[
                    dict(
                        rank=0,
                        layer=1,
                        l2=0.0002,
                        median_ms=3,
                        compiled={"sections": {}},
                    )
                ],
            )
        self.assertEqual(owner.compare([a, b])["tail_sections_changed"], [False])
        b["tails"][0]["l2"] = 0.01
        with self.assertRaises(ValueError):
            owner.compare([a, b])


if __name__ == "__main__":
    unittest.main()
