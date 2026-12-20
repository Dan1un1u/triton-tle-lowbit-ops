"""Screen a constant FP16 representation of exp(page_max) off device.

This checks only the coefficient of an interior partial sum. It is not an
error bound on the attention output. Keep torch imports local so a CPU-only
checkout can verify the saved report without the device stack.
"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from guard_policy import OUTER_EIGHT

LENGTHS = (16384, 24576, 32768)
SHIFTS = tuple(range(0, 37, 4))
N = 64
ROWS = 2 * (48 - len(OUTER_EIGHT)) * N * 16


def digest():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(record, source):
    assert record["source"] == digest()
    assert record["token_sha256"] == source["config"]["input_token_sha256"]
    assert record["panel_case"] == source["pv"]["panel_case"]
    assert record["layers"] == [i for i in range(48) if i not in OUTER_EIGHT]
    assert set(record["results"]) == set(map(str, LENGTHS))
    for k in record["results"].values():
        assert k["rows"] == ROWS
        assert math.isfinite(k["max"]) and 0 < k["max"] < 80
        assert set(k["shift"]) == set(map(str, SHIFTS))
        prev, zero = ROWS, 0
        for shift in SHIFTS:
            r = k["shift"][str(shift)]
            assert 0 <= r["overflow"] <= prev
            assert 0 <= zero <= r["significant_zero"] <= ROWS
            assert 0 <= r["overflow"] <= r["over_1pct"] <= r["over_01pct"] <= ROWS
            prev, zero = r["overflow"], r["significant_zero"]
    return record


def screen(root, ctx):
    import torch

    from contract import score_reference
    from screen_pages import load

    rows = torch.linspace(0, 8191, N).round().long()
    positions = (rows + ctx - 8192)[:, None, None]
    k_pos = torch.arange(ctx)[None, None, :]
    inner = torch.arange(ctx // 512)[None, None, :] < positions // 512
    inner[:, :, 0] = False
    maximum = -math.inf
    by_shift = {
        str(b): {"overflow": 0, "significant_zero": 0, "over_1pct": 0, "over_01pct": 0}
        for b in SHIFTS
    }
    count = 0
    for rank in range(2):
        data = root / f"pv-r{rank}"
        for layer in range(48):
            if layer in OUTER_EIGHT:
                continue
            cache = load(data / f"cache-{layer}.pt")
            qkv = load(data / f"rows-{layer}-{ctx}.pt")
            for g in range(2):
                heads = slice(8 * g, 8 * g + 8)
                k = (
                    cache["k"][: ctx // 512, g]
                    .permute(0, 2, 1, 3)
                    .reshape(ctx, 128)
                    .float()
                )
                q = qkv["qc"][rows, heads].reshape(-1, 128).float()
                s = qkv["qs"][rows, heads].reshape(-1, 1).float()
                score = score_reference(q @ k.T, s, ctx == 16384).view(N, 8, ctx)
                z = score.masked_fill_(k_pos > positions, -torch.inf).view(
                    N, 8, -1, 512
                )
                peak = z.amax(-1).clamp_min(-80.0)
                maximum = max(
                    maximum, float(peak.masked_fill(~inner, -torch.inf).max())
                )
                coef = peak.exp()
                weight = z.exp().sum(-1)
                weight /= weight.sum(-1, keepdim=True)
                assert torch.isfinite(weight).all()
                count += N * 8
                for b in SHIFTS:
                    alt = (coef / float(2**b)).half().float() * float(2**b)
                    r = by_shift[str(b)]
                    bad = (~alt.isfinite()) & inner
                    r["overflow"] += int(bad.any(-1).sum())
                    r["significant_zero"] += int(
                        ((alt == 0) & inner & (weight >= 0.01)).any(-1).sum()
                    )
                    err = ((alt - coef).abs() / coef).masked_fill(~inner, 0)
                    metric = (err * weight).sum(-1).masked_fill(bad.any(-1), math.inf)
                    assert not metric.isnan().any()
                    r["over_1pct"] += int((metric >= 0.01).sum())
                    r["over_01pct"] += int((metric >= 0.001).sum())
    return {"max": maximum, "rows": count, "shift": by_shift}


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    capture = json.loads((args.capture / "c8-result.json").read_bytes())
    record = {
        "source": digest(),
        "token_sha256": capture["config"]["input_token_sha256"],
        "panel_case": capture["pv"]["panel_case"],
        "layers": [i for i in range(48) if i not in OUTER_EIGHT],
        "results": {str(ctx): screen(args.capture, ctx) for ctx in LENGTHS},
    }
    print(json.dumps(verify(record, capture), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
