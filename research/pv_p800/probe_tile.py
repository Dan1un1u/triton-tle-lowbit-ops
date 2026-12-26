"""K640 half-panel diagnostics. No approximation in these results is a quality claim."""
import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch

N = 12
ROWS = 64
D = 128
K = 640
C = 160
ARMS = ("fp_ready", "i8_ready", "i8_shuffle", "i8_cast_pack", "i8_restore",
        "fp_shuffle", "qk_half", "qk_unit", "fp_no_mass", "s8_no_mass")


def panels(layer):
    f = torch.load(f"/input/tail-layer-{layer}.pt", map_location="cpu", weights_only=True)
    assert f["q"].shape == (32, 8192, 128) and f["k"].shape == (4, 32768, 128)
    assert f["q"].dtype == f["k"].dtype == torch.int8
    q, k, v, score, raw = [], [], [], [], []
    for j in range(N):
        h = j * 8 % 32 + j // 4
        a = (j * 11 % 128) * 64
        s = (j * 7 % 38) * K
        qq, kk = f["q"][h, a:a+ROWS], f["k"][h//8, s:s+K]
        r = kk.float() @ qq.float().T
        raw.append(r)
        q.append(qq)
        k.append(kk)
        x = (r / 160000).half().float()
        x *= f["ks"][h//8, s:s+K, None].half().float()
        x *= (f["qs"][h, a:a+ROWS] * 160000).half().float()
        score.append(x)
        v.append(f["v"][h//8, s:s+K].half().float())
    raw = torch.stack(raw)
    x, v = torch.stack(score), torch.stack(v)
    p = (x - x.amax(1, keepdim=True)).exp().half()
    step = v.abs().amax(1, keepdim=True).clamp_min(1.e-5) / 127
    values = torch.zeros((N, K, C), dtype=torch.half)
    values[:, :, :D] = v
    values[:, :, D] = 1.
    vint = torch.zeros_like(values, dtype=torch.int8)
    vint[:, :, :D] = (v/step).round().clamp(-127, 127).to(torch.int8)
    vint[:, :, D] = 1
    return (torch.stack(q), torch.stack(k), p, (p.float()*127).round().char(), values, vint), raw


def err(a, b):
    a, b = a.double(), b.double()
    delta = a - b
    return dict(l2=(delta.norm()/b.norm().clamp_min(1.e-30)).item(),
                max_abs=float(delta.abs().max()), different=int((a != b).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[144, 191])
    parser.add_argument("--arms", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    import vllm_xpu._C  # noqa
    from launch_sdnn import SdnnKernel
    from check_mixed_stripes_k512 import measure
    op = SdnnKernel("pv_tile", "pv_tile.xpubin")
    results = {"binary": hashlib.sha256(op.blob).hexdigest(), "repeats": args.repeats,
               "uuid": os.environ["P800_EXPECTED_UUID"], "shape": [N, ROWS, K, D]}
    for layer in args.layers:
        host, raw = panels(layer)
        _, _, p, code, v, vi = host
        inputs = [a.cuda() for a in host]
        outputs = [torch.empty(sh, dtype=dt, device="cuda") for sh, dt in (
            ((N, ROWS//32, C, 32), torch.float32), ((N, K, ROWS), torch.int8),
            ((N, 2, K, 32), torch.float32), ((N, K, ROWS), torch.float16),
            ((N, 6), torch.int64))]
        report = {}
        results[layer] = report
        def call(mode, reps):
            op(*inputs, *outputs, mode, reps, 127., clusters=N, cores=8)
        for mode in args.arms:
            print("DISPATCH", layer, mode, ARMS[mode])
            for a in outputs:
                a.fill_(float("nan") if a.is_floating_point() else -1)
            call(mode, 1)
            out, c, r, s, _ = [a.cpu() for a in outputs]
            row = {}
            if mode in (6,7):
                x = s if mode == 6 else r.transpose(1, 2).reshape(raw.shape)
                row["dot"] = err(x, (raw/160000).half() if mode == 6 else raw)
            else:
                fp = mode in (0, 5, 8)
                if not fp:
                    row["code"] = err(c, code)
                    row["code_span"] = [int(c.min()), int(c.max())]
                actual = out.transpose(2, 3).reshape(N, ROWS, C)
                ref = (p if fp else code).float().transpose(1, 2) @ (v if fp else vi).float()
                if mode == 4:
                    ref /= 127.
                row["dot"] = err(actual[:, :, :D], ref[:, :, :D])
                if mode<8:
                    row["mass"] = err(actual[:, :, D], ref[:, :, D])
                else:
                    # Physical bank stride stays 160, even with 128 logical columns.
                    assert row["dot"]["l2"]<1.e-4
            print("CHECK", ARMS[mode], row)
            call(mode, args.repeats)
            stats = outputs[-1].cpu()
            assert (stats[:, 4] == args.repeats).all()
            row["per_iter_clocks"] = [statistics.median(a)/args.repeats
                                      for a in stats[:, :4].T.tolist()]
            report[ARMS[mode]] = row
        if not args.trace:
            timed = measure({ARMS[m]: lambda m=m: call(m, args.repeats) for m in args.arms})
            for key, t in timed.items():
                row = report[key]
                row.update(t)
                row["ns_per_iter_including_setup"] = t["ms"]*1.e6/args.repeats
                print("COST", key, [round(x) for x in row["per_iter_clocks"]],
                      round(row["ns_per_iter_including_setup"]))
        else:
            for mode in args.arms:
                for _ in range(12):
                    call(mode, args.repeats)
                torch.cuda.synchronize()
        Path("tile_results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
