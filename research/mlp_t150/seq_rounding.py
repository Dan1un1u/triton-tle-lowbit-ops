"""Identify the effective FP32 contraction of the late Down epilogue.

Do not substitute a different answer for the independently specified
implementation L2. This file tests which arithmetic accounts for the byte diff.
"""

import torch
import reference as ref
import seq_joint as sj
import seq_tiles_test as tt
import micro as m


def test(c, host=False):
    assert torch.equal(c.a[3], c.b[3])
    got = sj.launch(c, (c.q, c.t), (128, 256, 64, 8, 2, 4))
    x, y = c.q.chunk(2)
    u, v = c.t.chunk(2)
    result = tt.sample(c)
    checks = {
        name: torch.empty_like(got) for name in ("separate", "left_fma", "right_fma")
    }
    if host:
        import sum_contract

        traffic = got.float().cpu()
        host_diffs = dict(separate=0, first_fma=0, second_fma=0, both_wide=0)
        packed = c.ix.long().cpu()
        weights = c.w.view(-1, 8).cpu()
        count = 0
    lo = 0
    for e, size in enumerate(c.sizes.tolist()):
        if not size:
            continue
        r = slice(lo, lo + size)
        pos = c.ix[r].long()
        a = ref.exact_dot(x[r], c.a[2][e]).float()
        b = ref.exact_dot(y[r], c.b[2][e]).float()
        s = u[r, None].float()
        t = v[r, None].float()
        w = c.a[3][e].reshape(1, -1).float()
        checks["separate"][pos] = ((a * s + b * t) * w).bfloat16()
        checks["left_fma"][pos] = (torch.addcmul(b * t, a, s) * w).bfloat16()
        checks["right_fma"][pos] = (torch.addcmul(a * s, b, t) * w).bfloat16()
        if host:
            ar = a.cpu().double() * s.cpu().double()
            br = b.cpu().double() * t.cpu().double()
            wr = w.cpu()
            target = traffic[packed[r]]
            for name, z in (
                ("separate", ar.float() + br.float()),
                ("first_fma", (ar + br.float().double()).float()),
                ("second_fma", (ar.float().double() + br).float()),
                ("both_wide", (ar + br).float()),
            ):
                host_diffs[name] += int(((z * wr).bfloat16().float() != target).sum())
            count += target.numel()
        lo += size
    assert lo == 32768
    if host:
        import seq_down as sd

        assert count == got.numel()
        result["host_full"] = host_diffs
        p = torch.empty((4096, 2048), device=c.w.device, dtype=torch.bfloat16)
        sd._pair_reduce[(16384,)](
            got, c.w, p, 16, 32, True, False, num_warps=4, enable_fp_fusion=False
        )
        actual = p.cpu()
        merge = {k: 0 for k in ("separate", "fused", "tree", "wide")}
        for i in range(0, 4096, 256):
            for k, vv in sum_contract.host_sums(
                traffic[i * 8 : (i + 256) * 8], weights[i : i + 256]
            ).items():
                merge[k] += int((actual[i : i + 256] != vv).sum())
        result["sum_full"] = merge
        print("HOST", host_diffs, merge, flush=True)
    result["observed"] = got.numel()
    result["errors"] = {
        k: dict(
            bytes_different=int((f.view(torch.uint8) != got.view(torch.uint8)).sum()),
            unequal=int((f != got).sum()),
            l2=ref.compare(got, f),
        )
        for k, f in checks.items()
    }
    result["explained_by_either"] = int(
        ((got == checks["left_fma"]) | (got == checks["right_fma"])).sum()
    )
    print("ROUND", c.rank, c.layer, result["errors"], flush=True)
    return result


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--host", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    rows = []
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for ch in map(int, args.chunks.split(",")):
            rows.append(test(tt.case(args.rank, ch), args.host))
            m.dump(rows)
