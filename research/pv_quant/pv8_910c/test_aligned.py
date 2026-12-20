"""Numerical invariants. Run under the same CPU PyTorch used by verify.py."""

import unittest

import torch

from contract import (
    FINE_PAGES,
    center_reference,
    digits,
    guarded_reference,
    online_fallback,
    reference,
    score_reference,
    split_codes,
)
from paired_tasks import benchmark_score, score


class TestAlignedPV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_center_prefix_and_ties(self):
        base = torch.empty((32768, 128)).zero_()
        base[:8192, :4] = torch.tensor([8.0, 24.0, -8.0, -24.0])
        base[8192:16384, :4] = torch.tensor([24.0, 8.0, -24.0, -8.0])
        self.assertEqual(
            center_reference(base, 16384)[:4].tolist(), [8.0, 22.0, -8.0, -22.0]
        )
        self.assertEqual(
            center_reference(base, 24576)[:4].tolist(), [15.0, 15.0, -15.0, -15.0]
        )
        old = center_reference(base)
        base[16384:] = 127
        self.assertTrue(center_reference(base).equal(old))
        self.assertTrue(
            center_reference(base, 16384).equal(center_reference(base[:16384]))
        )

    def test_history_all_c8_ranges(self):
        center = torch.arange(-119, 120).float()
        v = torch.cat(
            [torch.tensor([-127.0, 127.0]), torch.arange(-127, 128).repeat(2).float()]
        )
        v = v[:, None].expand(512, len(center))
        m, a = split_codes(v, center)
        self.assertTrue(torch.logical_or(a == 1, a == 2).all())
        self.assertLessEqual(float((m.float() * a - (v - center)).abs().amax()), 1)
        value = v.clone()
        value[1:] = 0
        value[0] = -127
        m, a = split_codes(value, center)
        self.assertTrue(torch.equal(a, torch.ones_like(a)))
        self.assertTrue(torch.equal(m[1:].float(), value[1:] - center))

    def test_ablation_includes_unprotected_first_value(self):
        v = torch.full((512, 128), -64.0)
        v[0] = 127
        center = torch.full((128,), -64.0)
        _, normal = split_codes(v, center)
        m, ablation = split_codes(v, center, keep_first=False)
        self.assertTrue((normal == 1).all())
        self.assertTrue((ablation == 2).all())
        self.assertTrue(((m.float() * ablation + center - v).abs() <= 1).all())

    def test_signed_bias_and_accumulator(self):
        g = torch.Generator().manual_seed(910)
        for c in (-119.0, -1.0, 0.0, 1.0, 119.0):
            v = torch.randint(-127, 128, (512, 128), generator=g).float()
            v[:, 0] = 127
            v[:, 1] = -127
            center = torch.full((128,), c)
            m, a = split_codes(v, center)
            p = torch.randint(0, 256, (4, 512), generator=g)
            p[0] = 255
            p[1] = 0
            p[2, 9:] = 0
            p[3, 510:] = 0
            lhs = p - 128
            single = lhs @ m.long() + 128 * m.long().sum(0)
            self.assertTrue(single.equal(p @ m.long()))
            raw = v.long()
            high = 128 * raw.sum(0) + lhs @ raw
            self.assertTrue(high.equal(p @ raw))
            self.assertLess(int(high.abs().max()), 2**24)
            self.assertTrue(torch.isfinite((high.double() / 512).half()).all())
            self.assertTrue(torch.isfinite((single.double() * a / 512).half()).all())

    def test_probability_digits(self):
        e = (torch.arange(0, 253 * 1024) / 1024).half().unique()
        high, low = digits(e)
        self.assertTrue(torch.equal(high, ((e + 1024) - 1024).float()))
        self.assertLessEqual(float((high + low / 128 - e.float()).abs().max()), 1 / 256)
        self.assertTrue((high - 128).to(torch.int8).float().equal(high - 128))
        self.assertTrue(low.to(torch.int8).float().equal(low))
        self.assertEqual(int(high[0]), 0)
        self.assertEqual(int(low[0]), 0)
        # A low digit at an exact negative half rounds toward +infinity.
        self.assertEqual(
            float(digits(torch.tensor([1.0 - 1.0 / 256]).half())[1][0]), 0.0
        )

    def test_anchors_and_tail_mass(self):
        n = 16384
        v = torch.full((n, 128), 38.0)
        v[0] = 111
        v[1] = -43
        v[8192] = 83
        y = torch.full((3, n), -torch.inf)
        y[0, 1] = 1.0
        y[1, 8192] = 2.0
        y[2, 0] = y[2, 1] = y[2, 8192] = 0.0
        scale = torch.full((128,), 0.25)
        ix = torch.arange(3)
        out = reference(y, v, scale, center_reference(v), ix)
        self.assertTrue(
            torch.allclose(
                out[:, 0],
                torch.tensor([-43.0, 83.0, 151.0 / 3]) * 0.25,
                rtol=0.006,
                atol=0.001,
            )
        )
        self.assertIn(FINE_PAGES, (3, 4, 5, 6, 7))

    def test_mask_never_uses_future_values(self):
        g = torch.Generator().manual_seed(305)
        length = 16384
        cut = 8192 + 243
        v = torch.full((length, 128), 72.0)
        v[8192:] = torch.randint(-20, 100, (8192, 128), generator=g).float()
        next_v = v.clone()
        next_v[cut:] = -127
        c = center_reference(v)
        old = split_codes(v, c)
        new = split_codes(next_v, c)
        self.assertFalse(torch.equal(old[1][16], new[1][16]))
        self.assertFalse(torch.equal(old[0][8192:cut], new[0][8192:cut]))
        ix = torch.tensor(
            [0, 1, 2, 3, 4, 5, 7, 16, 63, 64, 242, 243, 511, 512, 513, 8191]
        )
        x = torch.randn(len(ix), length, generator=g)
        x.masked_fill_(torch.arange(length)[None, :] > 8192 + ix[:, None], -torch.inf)
        scale = torch.linspace(1, 3, 128).bfloat16().float() / 128
        a = reference(x, v, scale, c, ix)
        b = reference(x, next_v, scale, c, ix)
        self.assertTrue(torch.equal(a[ix < 243], b[ix < 243]))
        self.assertGreater(int((a[ix >= 243] != b[ix >= 243]).sum()), 0)

    def test_sparse_mass_and_guard(self):
        length = 16384
        v = torch.zeros(length, 128)
        v[:1] = 16
        v[8193] = -20
        idx = torch.tensor([0, 1])
        x = torch.full((2, length), -torch.inf)
        x[0, 0] = 5.0
        x[1, 8193] = 6.0
        sv = torch.full((128,), 0.25)
        out = reference(x, v, sv, center_reference(v), idx)
        self.assertEqual(out[:, 0].tolist(), [4.0, -5.0])
        flag = torch.tensor([False, True])
        guarded, original = guarded_reference(
            x, x.clone(), torch.ones(2), v, sv, center_reference(v), idx, flag, flag
        )
        self.assertTrue(guarded[0].equal(out[0]))
        self.assertTrue(guarded[1:].equal(online_fallback(x[1:] * (128**-0.5), v * sv)))
        self.assertTrue(original.sum(1).equal(torch.ones(2)))

    def test_residual_stops_at_causal_window(self):
        """A tiny in-page weight is below the first digit but above the second."""
        for length, depth in ((16384, 3), (24576, 6), (32768, 6)):
            for ix in (0, 126, 511, 512, 8191):
                j = (length - 8192 + ix) // 512
                begin = 512 * (j - depth)
                v = torch.zeros(length, 128)
                v[begin + 1] = v[begin + 513] = 127
                x = torch.full((2, length), -torch.inf)
                x[0, begin : begin + 2] = torch.tensor([0.0, -7.0])
                x[1, begin + 512 : begin + 514] = torch.tensor([0.0, -7.0])
                y = reference(
                    x, v, torch.ones(128), torch.zeros(128), torch.tensor([ix, ix])
                )
                self.assertTrue((y[0] == 0).all())
                self.assertTrue(((y[1] > 0.1) & (y[1] < 0.13)).all())

    def test_prefix_replay_uses_same_number_of_residual_pages(self):
        """full_reference and ablation can present a page-aligned visible prefix."""
        gen = torch.Generator().manual_seed(412)
        for n in (16384, 24576, 32768):
            vc = torch.randint(-120, 121, (n, 128), generator=gen).float()
            center = center_reference(vc)
            scales = torch.linspace(1, 3, 128).bfloat16().float() / 128
            ix = torch.tensor([0, 1, 63, 507, 511, 512, 521, 6124, 8191])
            u = torch.randn(len(ix), n, generator=gen) * 2.5
            last = n - 8192 + ix
            u.masked_fill_(torch.arange(n)[None, :] > last[:, None], -torch.inf)
            y = reference(u, vc, scales, center, ix)
            for group in (last // 512).unique().tolist():
                selected = last // 512 == group
                end = 512 * (group + 1)
                trial = reference(u[selected, :end], vc[:end], scales, center)
                delta = (y[selected] - trial).norm() / y[selected].norm()
                # Reducing a different count of explicitly zero terms can change
                # the last FP32 bit before rounding the answer to BF16.
                self.assertLess(float(delta), 0.001)

    def test_long_tail_rewrite_is_causal_in_each_head(self):
        gen = torch.Generator().manual_seed(918)
        for n in (24576, 32768):
            start = n - 8192
            ix = torch.tensor([0, 19, 242, 243, 511, 512, 1023, 8191])
            u = torch.randn(len(ix), n, generator=gen)
            u.masked_fill_(torch.arange(n)[None, :] > start + ix[:, None], -torch.inf)
            for sign in (-1, 1):
                v = torch.full((n, 128), 85.0 * sign)
                v[0] = torch.arange(128) * sign
                v[1] = -v[0]
                v[start:] = (
                    torch.randint(-12, 106, (8192, 128), generator=gen).float() * sign
                )
                w = v.clone()
                w[start + 243 :] = -127 * sign
                c = center_reference(v)
                s = torch.linspace(2, 4, 128).bfloat16().float() / 128
                self.assertTrue(c.equal(center_reference(w)))
                self.assertFalse(
                    torch.equal(
                        split_codes(v, c)[1][start // 512],
                        split_codes(w, c)[1][start // 512],
                    )
                )
                a = reference(u, v, s, c, ix)
                b = reference(u, w, s, c, ix)
                self.assertTrue(a[ix < 243].equal(b[ix < 243]))
                self.assertFalse(a[ix >= 243].equal(b[ix >= 243]))

    def test_mask_proofs_must_cover_all_differences(self):
        import json

        from audit import audit_proofs

        event = {
            "item": "test",
            "layer": 2,
            "context": 24576,
            "rank": 1,
            "l2": 0.004,
            "rejects": 21,
            "flags": 1,
            "sq_error": 0.25,
            "sq_norm": 15625.0,
        }
        proof = {
            "method": "forced_union_v1",
            "halves": [3],
            "old_only": [],
            "new_only": [1],
            "common": 20,
            "sq_error": 0.1,
            "sq_norm": 12.0,
            "both_match": True,
        }

        def audited(record):
            return audit_proofs([{**event, "guard_proof": json.dumps(record)}])

        self.assertEqual(len(audited(proof)), 1)
        for field, value in (
            ("both_match", False),
            ("common", 19),
            ("new_only", [6]),
            ("halves", []),
            ("old_only", [1]),
            ("sq_error", 1.0),
            ("sq_norm", -1.0),
        ):
            with self.assertRaises(AssertionError):
                audited({**proof, field: value})
        with self.assertRaises((KeyError, AssertionError)):
            audit_proofs([event])
        with self.assertRaises(AssertionError):
            audit_proofs([{**event, "flags": 0, "guard_proof": json.dumps(proof)}])
        self.assertEqual(audit_proofs([{**event, "flags": 0}]), [])

    def test_score_handoff(self):
        dot = torch.tensor([[2048.0, 512.0, 1536.0, 136192.0, -133120.0]])
        s = torch.ones(1, 1) * (0.5**0.5) / 64
        a = score_reference(dot, s, False)
        b = score_reference(dot, s, True)
        self.assertTrue(a.equal(torch.tensor([[2.0, 0.0, 2.0, 127.0, -128.0]])))
        self.assertTrue(b.equal(torch.tensor([[2.0, 0.5, 1.5, 133.0, -130.0]])))

    def test_eos_is_a_hard_boundary(self):
        class Fake:
            def token_to_id(self, _):
                return 0

            def decode(self, tokens, skip_special_tokens=False):
                return "".join(map(chr, tokens))

        tok = Fake()
        ids = (
            list(map(ord, "**The correct answer is (C)**"))
            + [0]
            + list(map(ord, "The correct answer is A"))
        )
        self.assertTrue(benchmark_score(tok, ids, "C")["correct"])
        self.assertFalse(benchmark_score(tok, ids, "A")["correct"])
        self.assertIsNone(benchmark_score(tok, [0], "D")["choice"])
        self.assertTrue(
            score(tok, list(map(ord, "123456 654321")), [123456, 654321])["exact"]
        )
        self.assertFalse(
            score(tok, list(map(ord, "654321 123456")), [123456, 654321])["correct"]
        )


if __name__ == "__main__":
    unittest.main()
