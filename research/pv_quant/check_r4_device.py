"""BI-V150 checks on synthetic data. Run inside the pinned overlay with one idle die."""

import torch

import r4_kernels as kernels
from r4_weights import pack, signs, transform


def unpack(p):
    nibbles = torch.stack((p & 15, p >> 4), -1).flatten(-2).to(torch.int8)
    return (nibbles ^ 8) - 8


@torch.no_grad()
def check():
    torch.set_num_threads(4)
    gen = torch.Generator().manual_seed(150)
    x = torch.randn((8192, 768), generator=gen).bfloat16()
    x[0].zero_()
    gate, up = x.half().float().chunk(2, -1)
    hidden = (torch.nn.functional.silu(gate) * up).half().float()
    for mode in ("plain", "h64", "h128", "s128"):
        a, sa = kernels.direct(x.cuda(), mode, signs(mode, 0).cuda(), 1, 1, 1)
        ref = transform(hidden, mode, 0)
        scale = ref.abs().amax(-1) / 7
        q = (ref / torch.where(scale > 0, scale, 1)[:, None]).round().clamp(-8, 7)
        target = q * scale[:, None]
        restored = unpack(a.cpu()).float() * sa.cpu()[:, None]
        error = (restored - target).norm() / target.norm()
        print(mode, "SwiGLU to A4 relative L2", float(error), flush=True)
        assert error < 0.01 and sa[0].item() == 0 and not a[0].any()

    # Exercise sign extension, empty experts, partial tiles and nontrivial routing.
    counts = [0, 1, 191] + [64] * 125
    q = torch.randint(-8, 8, (8192, 384), dtype=torch.int8, generator=gen)
    w = torch.randint(-8, 8, (128, 2048, 384), dtype=torch.int8, generator=gen)
    packed = pack(q.view(1, 8192, 384)).permute(0, 1, 3, 2, 4).reshape(8192, 192)
    routes = torch.randperm(8192, generator=gen)
    weights = kernels.relayout(pack(w).cuda())
    args = (
        packed.cuda(),
        weights,
        torch.ones(8192, device="cuda"),
        torch.ones((128, 2048), device="cuda"),
        torch.tensor(counts, dtype=torch.int32, device="cuda"),
        routes.int().cuda(),
        (3, 64, 256, 4, 1, 1, 1),
    )
    got = kernels.down(*args, integer=True).cpu()[routes]
    # Products and partial sums are all exactly representable in CPU FP32.
    expected = torch.cat(
        [a.float() @ b.float().T for a, b in zip(q.split(counts), w)]
    ).int()
    assert torch.equal(got, expected), (got - expected).abs().max()
    print("INT32 exact elements", got.numel(), flush=True)


if __name__ == "__main__":
    check()
