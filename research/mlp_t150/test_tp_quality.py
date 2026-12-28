"""Host regression checks for transport size, escaping and locked blind inputs."""

from pathlib import Path
import unittest
import numpy as np
import squad_complement as panel
from tp_modes import column_words


class Transport(unittest.TestCase):
    def test_packet_extent(self):
        # Size is per receiving slot. Do not mistake a reserved spill address
        # space for bytes sent over the interconnect.
        for width, mib in (
            (2, 20.5),
            (3, 22.5),
            (4, 24.5),
            (8, 32),
            (-3, 38.5),
            (-4, 40.5),
        ):
            self.assertEqual(column_words(width) * 2, int(mib * 2**20))
        with self.assertRaises(AssertionError):
            column_words(1)

    def test_every_bf16_pattern(self):
        vals = np.arange(65536, dtype=np.uint32)
        exps = (vals >> 7) & 255
        sf = (vals & 127) | ((vals >> 8) & 128)
        for width in (3, 4):
            esc = (1 << width) - 1
            for gap in [0, 1, esc - 1, esc, esc + 1, 255]:
                high = np.minimum(255, exps + gap)
                code = np.minimum(esc, high - exps)
                # Junk fills the untouched memory beyond the mask.
                saved = np.where(code == esc, exps, 255 - exps)
                exp = np.where(code == esc, saved, high - code)
                restored = ((sf & 128) << 8) | (exp << 7) | (sf & 127)
                np.testing.assert_array_equal(restored, vals)

    def test_complement_index(self):
        info = panel.index(Path(__file__).parent / "evidence/extra_squad_index.json")
        self.assertEqual(sum(row["n"] for row in info.values()), 692)
        for i in range(6):
            row = info[str(i)]
            self.assertEqual(len(row["topics"]), panel.count(i))
            with self.assertRaises(AssertionError):
                panel.check(
                    [dict(domain="squad", input_hash="0" * 64)] * row["n"],
                    i,
                    row["sha256"],
                    info,
                )


class PairedScoring(unittest.TestCase):
    def test_reject_different_questions(self):
        from precision_audit import paired

        rows = {
            "x": [dict(input_hash="x", domain="squad")],
            "y": [dict(input_hash="y", domain="squad")],
        }
        with self.assertRaises(AssertionError):
            paired(rows, "x", "y", np.random.default_rng(1))

    def test_result_order(self):
        from precision_audit import paired

        def row(j, correct):
            return dict(
                input_hash=str(j),
                domain="squad",
                correct=correct,
                output_hash=str(correct),
                token_f1=1.0 if correct else 0.5,
                reruns=0,
                prefill_s=3.0,
                decode_s=1.6,
                wall_s=4.7,
            )

        x = [row(j, True) for j in range(4)]
        y = [row(j, j != 3) for j in range(4)]
        z = paired(
            {"x": x, "y": y}, "x", "y", np.random.default_rng(4), ["a", "b", "b", "c"]
        )
        self.assertEqual((z["won"], z["lost"], z["identical_full_outputs"]), (1, 0, 3))
        self.assertEqual(z["delta_pp"], 25)
        self.assertEqual(z["article_count"], 3)
        self.assertEqual(z["wall_s"]["speed"], 1)
        self.assertEqual(z["token_f1"]["delta_pp"], 12.5)

        from precision_audit import describe, OLD, EXACT

        res = describe({"native": x, OLD: y, EXACT: x}, [(EXACT, OLD)])
        changes = res["transitions"]["native"]
        self.assertEqual(changes["fixed_among_old_misses_on_native_hits"], 1)
        self.assertEqual(changes["native_old_x4"]["111"], 3)
        self.assertEqual(changes["new_misses_on_previously_shared_hits"], 0)
        with self.assertRaises(AssertionError):
            describe({"native": x[::-1], OLD: y, EXACT: x}, [(EXACT, OLD)])
