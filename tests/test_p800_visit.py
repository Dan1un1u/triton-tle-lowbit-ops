"""The probe changes history load order only. Exhaust all legal K640 commands."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


LAB = Path(__file__).resolve().parents[1] / "research/pv_p800"
with patch.object(sys, "path", [str(LAB), *sys.path]):
    from support_oracle import cuts
    from visit_geometry import Visit


def hardware(word, ctx, tiles):
    # Physical panel 0 must stay put, as must partial history and the diagonal.
    if word < 0:
        word = -word
        a = 1 + ((word >> 6) & 63)
        left = (word >> 12) & 63
        skip = (word >> 18) & 63
        count = word & 63
        extra = count-left
        if not (left > 0 and extra > 0 and skip > 0 and a+count+skip <= (ctx-8192)//640):
            return [], list(range(tiles))
    else:
        word = (word >> (12 if ctx == 32768 else 0)) & 4095
        a = 1 + (word >> 6)
        count = word & 63
        extra = skip = 0
    order = list(range(tiles))
    end = a+count
    for t in range(end-extra, end+skip):
        order[t] += skip if t < end else -extra
    return order[a:end], order


class VisitChecks(unittest.TestCase):
    def test_all_encodings(self):
        for ctx, n in [(24576, 24), (32768, 37)]:
            universe = set()
            for pos in cuts(n, "two")[0]:
                v = Visit(*map(int, pos))
                cmd = v.instruction(ctx)
                self.assertNotIn(cmd, universe)
                universe.add(cmd)
                self.assertEqual(int(float(cmd)), cmd)
                selected, order = hardware(cmd, ctx, n+3)
                self.assertEqual(order, [0]+[i+1 for i in v.order(n)]+[n+1, n+2])
                self.assertEqual(selected, list(range(1+v.a,1+v.b))+list(range(1+v.c,1+v.d)))
                s, raw = hardware(v.instruction(ctx, False), ctx, n+3)
                self.assertEqual(raw, list(range(n+3)))
                self.assertEqual(s, list(range(1+v.a, 1+v.a+v.length)))

    def test_unsafe_descriptor(self):
        self.assertEqual(hardware(-(23 | (7<<12) | (2<<18)),24576,27),([],list(range(27))))
        for bad in [(-1, 2), (3, 6, 4, 7), (2, 4, 4, 5), (0, 25), (3, 5, 9, 25)]:
            with self.assertRaises(ValueError):
                Visit(*bad).instruction(24576)
        with self.assertRaises(ValueError):
            Visit(0, 1).instruction(16384)


if __name__ == "__main__":
    unittest.main()
