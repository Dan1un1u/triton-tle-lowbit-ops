"""Run in the pinned CPU PyTorch image. Hardware and model data are unnecessary."""

import unittest


class RouteMathTest(unittest.TestCase):
    def test_exponents_and_accumulation(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires CPU PyTorch")
        from route_math import cpu_sum, base_exponent, MAX_SHIFT

        for seed in range(6):
            torch.manual_seed(seed)
            t = 16384
            d = 32
            ws = torch.randn(d).abs() * (0.002 * (seed + 1))
            xs = torch.rand(t, 8) * torch.pow(2.0, torch.randint(-22, 16, (t, 1)))
            xs[0] = 0
            dot = torch.randint(-49152, 49153, (8, t, d)).half().float()
            a = (dot * xs.T[:, :, None]) * ws
            indices = torch.arange(t)
            order = torch.randperm(t * 8)
            sorted_fold = xs.flatten()[order]
            total, mult = cpu_sum(a, sorted_fold, order, ws, indices)
            q = base_exponent(float(ws.max()))
            peak = xs.abs().max(1).values
            bits = peak.view(torch.int32) >> 23
            g = (q + 127 - bits).clamp(max=MAX_SHIFT)
            x = ((127 + g) << 23).view(torch.float32)
            inv = ((127 - g) << 23).view(torch.float32)
            assert torch.equal(x, mult) and torch.equal(x * inv, torch.ones_like(x))
            mapped = sorted_fold * x.index_select(0, (order // 8).int())
            reconstructed = (
                torch.empty_like(mapped).scatter_(0, order, mapped).view(t, 8)
            )
            device = ((dot * reconstructed.T[:, :, None]) * ws).round().to(torch.int32)
            assert torch.equal(total, device.sum(0, dtype=torch.int32))
            self.assertLess(int(device.abs().max()), 2**28)


if __name__ == "__main__":
    unittest.main()
