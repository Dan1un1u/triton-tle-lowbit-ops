"""Validate the two-spacing formula with integer distances, independent of the GPU."""

import unittest
import numpy as np


def pairs():
    # For a fixed normal maximum, list every possible BF16 mantissa and
    # relative exponent down through 2^-11, below all tested half steps.
    peak, amount, shift = np.mgrid[128:256, 128:256, 0:12]
    high = (peak << shift).flatten()
    a = amount.flatten()
    keep = a <= high
    return np.r_[a[keep], 0, 0], np.r_[high[keep], 0, 127]


def independent(x, high, c, ratio):
    levels = np.array([j if j <= c else c + (j - c) * ratio for j in range(128)])
    ends = levels[1:] + levels[:-1]
    target = x * (2 * levels[-1])
    # Exact integer comparison with all interval boundaries in small chunks.
    ans = np.empty(len(x), dtype=np.int16)
    for start in range(0, len(x), 2048):
        s = slice(start, start + 2048)
        dif = target[s, None] - high[s, None] * ends
        closer = (dif > 0) | (
            (dif == 0) & (np.arange(127) % 2 == 1) & (high[s, None] > 0)
        )
        ans[s] = closer.sum(1)
    return ans


def fast(x, high, c, ratio):
    a = high.astype(np.float32)
    v = x.astype(np.float32) * (c + (127 - c) * ratio)
    z = v / np.where(a > 0, a, 1.0)
    z = np.minimum(z, (z + (ratio - 1) * c) * (1.0 / ratio))
    j = z.astype(np.int32)
    mid = (
        2 * (j + np.maximum(0, j - c) * (ratio - 1)) + np.where(j < c, 1, ratio)
    ).astype(np.float32) * a
    return np.minimum(127, j + ((2 * v > mid) | ((2 * v == mid) & (j % 2 == 1))))


class Grid(unittest.TestCase):
    def test_half_way_and_exponent_boundary(self):
        x, y = pairs()
        for c, r in ((127, 1), (95, 2), (63, 2), (80, 2), (111, 4), (95, 4), (1, 4)):
            with self.subTest(c=c, ratio=r):
                np.testing.assert_array_equal(independent(x, y, c, r), fast(x, y, c, r))
                self.assertEqual(fast(x, y, c, r)[-2], 0)


if __name__ == "__main__":
    unittest.main()
