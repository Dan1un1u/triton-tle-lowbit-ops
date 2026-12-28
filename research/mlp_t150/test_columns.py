"""Host checks of the TP address permutation, tile coverage and evidence policies."""

import itertools
import unittest
from collections import Counter

import numpy as np
import tp_modes as modes
from robustness import PREFILL
from seq_audit import symbols


def layouts():
    # All ordered compositions of eight 256-channel tiles.
    for count in range(1, 8):
        for cuts in itertools.combinations(range(1, 8), count):
            bounds = (0, *cuts, 8)
            yield tuple((y - x) * 256 for x, y in zip(bounds, bounds[1:]))


class Columns(unittest.TestCase):
    def test_group_order(self):
        rng = np.arange(8192 * 64, dtype=np.int32)
        token_major = rng.reshape((8192, 64))
        # Independent reference by concatenating the 32-channel stripes.
        for sizes in layouts():
            start = 0
            parts = []
            for width in sizes:
                # End groups on both sides of every boundary and row start.
                cols = width // 32
                end = 8192 * cols
                j = np.array(
                    [0, 1, cols - 1, cols, cols + 1, end - cols, end - 2, end - 1]
                )
                emitted = start * 256 + j
                expected = token_major[:, start // 32 : start // 32 + cols]
                inv = (j // cols) * 64 + j % cols + start // 32
                np.testing.assert_array_equal(inv, expected[j // cols, j % cols])
                self.assertEqual(emitted[0], start * 256)
                self.assertEqual(emitted[-1] + 1, (start + width) * 256)
                start += width
                parts.append(expected)
            self.assertEqual(start, 2048)
            if len(parts) <= 3:
                flat = np.concatenate([p.reshape(-1) for p in parts])
                a, c = sizes[0], sizes[-1]

                def undo(t, w):
                    return (t // (w // 32)) * 64 + t % (w // 32)

                first = undo(rng, a)
                tail = undo(rng - (2048 - c) * 256, c) + (2048 - c) // 32
                if len(parts) == 3:
                    middle = undo(rng - 256 * a, 2048 - a - c) + a // 32
                    tail = np.where(rng < 256 * (2048 - c), middle, tail)
                np.testing.assert_array_equal(
                    flat, np.where(rng < a * 256, first, tail)
                )
        self.assertEqual(8192 * 2048 + 8192 * 512 + 8192 * 64, 21495808)

    def test_no_stale_tile_or_crossing(self):
        for count in range(1, 8):
            for nxt in range(1, 9 - count):
                for g in (64, 128, 256, 512):
                    width = count * 256
                    tx = 2 * width // g
                    dot = 3 * nxt
                    k = np.arange(128 * (tx + dot))
                    lane = k % (tx + dot)
                    block = k // (tx + dot)
                    emit = (block * tx + lane)[lane < tx]
                    compute = (block * dot + lane - tx)[lane >= tx]
                    np.testing.assert_array_equal(emit, np.arange(width * 256 // g))
                    self.assertTrue((emit[-1] + 1) * g == 8192 * width // 32)
                    # One padded task group, guarded by tile < 383.
                    np.testing.assert_array_equal(
                        compute[compute // nxt < 383], np.arange(383 * nxt)
                    )

    def test_no_silent_dispatch_change(self):
        self.assertEqual(symbols("e2g32"), PREFILL)
        for name, (a, b, _, _) in modes.COLUMNS.items():
            self.assertEqual(modes.control(name), "e2g32")
            keys = symbols(name)
            self.assertFalse(
                keys & {"_down_store", "_combine", "_shrink", "_piece", "_owner_gate"}
            )
            self.assertTrue(
                {"_twin_gate", "_tp_first", "_tp_step", "_tp_end", "_tp_finish"} <= keys
            )
            hits = Counter(modes.expected(name, keys))
            self.assertEqual(hits["_tp_step"], 192 * (1 + int(a + b < 2048)))
            self.assertTrue(all(hits[k] == 192 for k in keys - {"_tp_step"}))


if __name__ == "__main__":
    unittest.main()
