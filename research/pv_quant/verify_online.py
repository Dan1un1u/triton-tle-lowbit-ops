"""Check all 8192 x 16 x 128 outputs against the specified PyTorch policy.

Unlike timing, this computes scores in chunks in ordinary PyTorch. FP32 exactly
represents both the QK and single-page unsigned PV integer dot products.
"""

import hashlib
import json
import math
import sys
import time

import torch

from head import Replay
from online import FROZEN_HASH, PLANS, base, make, resolve


@torch.inference_mode()
def reference(o, plan, output_dtype=torch.bfloat16, device="cuda", static_v=None,recode=False):
    fp16 = plan == "fast"
    bfp = plan == "bfp"
    half = not bfp
    # Read codes from the capture, not the candidate's scratch buffers.
    q, k, v, qs, ks, vs = [
        o.d[key].to(device).float()
        for key in ("full_q", "k", "v", "full_qs", "ks", "vs")
    ]
    levels = 127 if getattr(plan, "phase", None) == 0 else 255
    if static_v is not None:
        codes, scale, center = static_v
        vs = torch.ones_like(vs)
        residual = (codes - center).reshape(-1, 128, 2, 128).permute(0, 2, 3, 1)
        v = residual.round().clamp(-127,127) if recode else residual.clamp(-128, 127)
    output = torch.zeros((2, 65536, 128), dtype=torch.float32, device=device)
    ideal = torch.zeros_like(output)
    for g in (0, 1):
        qg = q[g].reshape(-1, 128)
        qscale = qs[g].reshape(-1) * o.scale
        keys = k[:, g].reshape(-1, 128).contiguous()
        sk = ks[:, g].reshape(-1)
        vc = v[:, g].transpose(-1, -2).contiguous()
        sv = vs[:, g].reshape(-1)
        val = vc.flatten(0, 1) * sv[:, None]
        if static_v is not None:
            val = residual[:, g].transpose(-1, -2).reshape(-1, 128)
        vb = val.half().float() if half else val.bfloat16().float()
        for t in range(128):
            i = 512 * t
            first = o.n - 8192 + i // 8
            limit = first // 128 + 1
            b = limit * 128
            r = slice(i, i + 512)
            raw = qg[r] @ keys[:b].T
            s = raw * (qscale[r, None] * sk[None, :b])
            mask = first % 128 + torch.arange(512, device=device) // 8
            s[:, -128:].masked_fill_(
                torch.arange(128, device=device)[None, :] > mask[:, None], -torch.inf
            )
            if fp16:
                # FP16 rounds after subtracting the running maximum. Keep the
                # computation vectorized, re-express all tiles at the last maximum.
                scores = s.unflatten(-1, (-1, 128))
                running = scores.amax(-1).cummax(-1).values
                rel = (scores - running[:, :, None]).exp2()
                weight = (running - running[:, -1:]).exp2()[:, :, None]
                fp = (rel * weight).flatten(-2)
                ap = (rel.half().float() * weight).flatten(-2)
                den = fp.sum(-1, keepdim=True)
                output[g, r] = (ap @ vb[:b]) / den
                ideal[g, r] = (fp @ val[:b]) / den
                continue
            w = s.exp2()
            den = w.sum(-1, keepdim=True)
            if bfp:
                output[g, r] = (w.bfloat16().float() @ vb[:b]) / den
                ideal[g, r] = (w @ val[:b]) / den
                continue
            left = min(b, plan.prefix * 128)
            right = max(left, b - plan.suffix * 128)
            if half:
                ext = torch.cat((w[:, :left], w[:, right:]), dim=1).unflatten(
                    -1, (-1, 128)
                )
                factor = ext.sum(-1, keepdim=True).clamp_min(1.0e-30) / 1024
                p = (ext / factor).half().float().transpose(0, 1)
                extv = torch.cat((vb[:left], vb[right:b])).unflatten(0, (-1, 128))
                f = (torch.bmm(p, extv) * factor.transpose(0, 1)).sum(0)
            if right == left:
                output[g, r] = f / den
                ideal[g, r] = (w @ val[:b]) / den
                continue
            if plan.float_interior:
                core = (
                    w[:, left:right].bfloat16().float()
                    @ val[left:right].bfloat16().float()
                )
                output[g, r] = (f + core) / den
                ideal[g, r] = (w @ val[:b]) / den
                continue
            z = (w[:, left:right] * sv[None, left:right]).reshape(512, -1, 128)
            peak = z.amax(-1, keepdim=True).clamp_min(1e-30)
            if plan.phase > 1:
                c = torch.arange(128, device=device)
                bins = 128 if plan.phase == 97 else 16
                offset = (c * plan.phase % bins) * (256 // bins) + 128 // bins
                if plan.phase in (12, 14):
                    u = c * 5 % 16
                    offset = torch.where(
                        (u < 2) | (u >= 14),
                        16 * u + 8,
                        plan.phase * u + 128 - 15 * plan.phase // 2,
                    )
                fixed = (z * (65280.0 / peak) + offset).round()
                code = torch.floor(fixed / 256.0).clamp(0, 255)
            else:
                code = (z * (levels / peak)).round().clamp(0, levels)
            sub = vc[plan.prefix : limit - plan.suffix]
            dots = torch.bmm(code.transpose(0, 1), sub)
            if plan.debias:
                correction = ((offset.float() - 128) @ sub / 1024).round()
                dots -= correction[:, None, :]
            mixed = f + (dots * peak.transpose(0, 1) * (1.0 / levels)).sum(0)
            output[g, r] = mixed / den
            ideal[g, r] = (w @ val[:b]) / den

    if static_v is not None:
        output = (output + center[:, None, :]) * scale[:, None, :]
        ideal = (ideal + center[:, None, :]) * scale[:, None, :]

    def user(x):
        return x.reshape(2, 8192, 8, 128).transpose(0, 1).reshape(8192, 16, 128)

    return user(output).to(output_dtype).float(), user(ideal)


def measure(o, arm, full):
    cases = {}
    for name in ("bf", arm):
        cases[name] = make(o, name)
        cases[name][0]["total"].replay()
        assert int(cases[name][3].sum()) == 0
    base = cases["bf"][2]
    y = cases[arm][2]
    rec = {}
    if "live_arm" in o.d:
        assert o.d["live_arm"] == arm
        full_hash = hashlib.sha256(
            memoryview(y.contiguous().view(torch.uint8).cpu().numpy())
        ).hexdigest()
        assert full_hash == o.d["live_hash"], (arm, o.n, o.d["rank"], o.d["layer"])
        rec["live_hash_matched"] = True
        observed = y
    else:
        observed = base
    assert torch.equal(observed[list(o.d["positions"])].cpu(), o.d["observed"])
    rec["cubin_sha256"] = cases[arm][1]["cubin_sha256"]

    def stats(x, z):
        e = (x.float() - z.float()).square().sum(-1)
        ref = z.float().square().sum(-1)
        err = float(e.sum())
        norm = float(ref.sum())
        assert math.isfinite(err + norm) and norm > 0
        return [math.sqrt(err / norm), err, norm]

    rec["vs_bf"] = stats(y, base)
    if full:
        t0 = time.monotonic()
        key = resolve(arm, o.d["layer"], o.n)
        expected, fp = reference(o, key if key in ("fast", "bfp") else PLANS[key])
        rec["all_impl"] = stats(y, expected)
        assert rec["all_impl"][0] < 0.01, rec
        rec["all_float"] = stats(y, fp)
        rec["bf_float"] = stats(base, fp)
        rec["secs"] = time.monotonic() - t0
    return rec


if __name__ == "__main__":
    assert base.SOURCE_SHA256 == FROZEN_HASH
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    arm = sys.argv[1]
    full = int(sys.argv[2])
    specs = sys.argv[3:]
    if specs == ["first"]:
        specs = [f"8192,{r},{l}" for l in range(48) for r in range(2)]
    if specs == ["mid"]:
        specs = [f"16384,{r},{l}" for l in range(48) for r in range(2)]
    if specs == ["all"]:
        specs = [
            f"{n},{r},{l}" for n in [32768, 24576] for l in range(48) for r in range(2)
        ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in specs:
            n, r, l = map(int, spec.split(","))
            obj = Replay(n, r, l)
            rec = measure(obj, arm, full)
            print(
                json.dumps(dict(n=n, r=r, l=l, arm=arm, **rec), allow_nan=False),
                flush=True,
            )
            del obj
