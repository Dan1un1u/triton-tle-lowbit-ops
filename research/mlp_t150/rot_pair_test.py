"""Diagnose the pre-MoE stability of the unmodified FL W8A8 control.

Half rotation with an exact cos=0 and sin=1 gives a known answer in BF16.
Reset all values before each attempt. Count errors predicted by reading the
partner component *after* the latter was rotated, as well as all others.
This never changes the installed backend or the production candidate.
"""

import argparse
import importlib
import json
from pathlib import Path
import torch


def check(data):
    low, high = data.chunk(2, dim=-1)
    left = low != -2.0
    right = high != 1.0
    other = (left & (low != -1.0)) | (right & (high != -2.0))
    return dict(
        low=int(left.sum()),
        high=int(right.sum()),
        both=int((left & right).sum()),
        unexplained=int(other.sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int)
    p.add_argument("--repeats", type=int, default=12)
    a = p.parse_args()
    mod = importlib.import_module("flag_gems.modules.rotary_embedding")
    kern = importlib.import_module("flag_gems.fused.rotary_embedding")
    forward = mod.gems_rope_forward
    record = dict(
        cpp=bool(mod.use_c_extension), file=kern.__name__, rank=a.rank, cases={}, jit={}
    )
    for n in (8192, 1):
        t = torch.empty((n, 16, 128), device="cuda", dtype=torch.bfloat16)
        t[:, :, :64] = 1.0
        t[:, :, 64:] = 2.0
        s = t[:, :2].contiguous()
        pos = torch.arange(n, device="cuda", dtype=torch.int64)
        cs = torch.empty((n, 128), device="cuda", dtype=torch.bfloat16)
        cos, sin = cs.chunk(2, -1)
        cos.zero_()
        sin.fill_(1.0)
        for mode in ("inplace", "independent", "w0", "w1", "w2", "w4", "w8"):
            hist = []
            for i in range(a.repeats):
                q, k = t.clone(), s.clone()
                if mode.startswith("w"):
                    op = kern.apply_rotary_pos_emb_inplace_kernel.fn
                    kw = {} if mode == "w0" else dict(num_warps=int(mode[1]))
                    compiled = op[(n,)](
                        q,
                        k,
                        cos,
                        sin,
                        pos,
                        *q.stride(),
                        *k.stride(),
                        1,
                        128,
                        128,
                        None,
                        16,
                        2,
                        128,
                        128,
                        False,
                        MAX_POSITION_EMBEDDINGS=n,
                        **kw,
                    )
                    if i == 0:
                        record["jit"][f"{n}/{mode}"] = dict(
                            num_warps=compiled.metadata.num_warps,
                            specialization=compiled.hash,
                            regs=compiled.n_regs,
                            smem=compiled.metadata.shared,
                        )
                else:
                    q, k = forward(
                        q,
                        k,
                        cos,
                        sin,
                        position_ids=pos,
                        rotary_interleaved=False,
                        inplace=mode == "inplace",
                    )
                hist.append([check(q), check(k)])
            name = f"{n}/{mode}"
            record["cases"][name] = hist
            print(
                "RESULT",
                name,
                sum(v["low"] + v["high"] for h in hist for v in h),
                sum(v["unexplained"] for h in hist for v in h),
            )
            Path("/reports/rows.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
