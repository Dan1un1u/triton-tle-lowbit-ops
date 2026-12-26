"""Replay real repaired tokens on a graph and check the effective PyTorch contract."""

import argparse
import json
from pathlib import Path

import torch
from fixtures import encode
from operator_base import Fixture, distance
from pv_op import Candidate
from pv_ref import reference
from pv_stage import (
    FRONT,
    Native,
    aligned_v,
    centered_fit,
    edge_width,
    exp_mode,
    fp_control,
    isolated,
    k_correction,
    p_levels,
    policy,
    range_factor,
    refit,
    shift_limits,
    token_rescue,
)
from survey import score_block


def positions(flags):
    # A 32-row wave covers four tokens and eight query heads per token.
    result = []
    for h, row in flags.nonzero().tolist():
        mask = int(flags[h, row])
        assert row % 2 == 0 and 0 < mask <= 15
        for bit in range(4):
            if (mask >> bit) & 1:
                result.append((row * 2 + bit, h))
    assert len(result) == len(set(result))
    return result


def stable(logits, v):
    """Independent FP32 max and normalizer; raw FP16 operands, 64 tokens per physical page."""
    peak = torch.full((8, 1), -float("inf"), device=v.device)
    total = torch.zeros_like(peak)
    acc = torch.zeros((8, 128), dtype=torch.float32, device=v.device)
    for z, values in zip(logits.split(64, dim=1), v.split(64)):
        updated = torch.maximum(peak, z.amax(dim=1, keepdim=True))
        keep = torch.exp2(peak - updated)
        w = torch.exp2(z - updated)
        total = keep * total + w.sum(1, keepdim=True)
        acc = keep * acc + w.half().float() @ values.half().float()
        peak = updated
    assert torch.isfinite(acc).all() and (total >= 1).all()
    return acc / total


@torch.no_grad()
def test(api, var, layer, n):
    assert policy(var)[1] == 2 and token_rescue(var)
    f = Fixture(layer, n, torch.bfloat16, vendor=False)
    c = Candidate(f, api, 256, var)
    prep = c(False).clone()
    ff = c.flags.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        c()
        c()
        with torch.cuda.graph(graph, stream=stream):
            output = c()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        c.flags.zero_()
        output.fill_(float("nan"))
        graph.replay()
        assert torch.equal(ff, c.flags) and torch.equal(prep, output)
    selected = positions(ff)
    item = dict(
        layer=layer,
        keys=n,
        graph_replays=3,
        rescued_waves=int(ff.count_nonzero()),
        tokens=len(selected),
        rows=[],
    )
    if not selected:
        return item
    ref, _, physical, _, _, _ = reference(
        f.raw,
        policy(var)[2],
        c.tail,
        edge_width(var),
        k_correction(var),
        exp_mode(var),
        p_levels(var),
        centered_fit(var),
        refit(var),
        fp_control(var),
        shift_limits(var, n),
        None,
        aligned_v(var),
        FRONT[var] if n == 8192 else 0,
        range_factor(var, n),
        [] if isolated(var, n) else None,
    )
    item["before_l2"] = distance(output, ref)
    q, qs = encode(f.q)
    k, ks = encode(f.k)
    v, vs = encode(f.v)
    val = v.float() * vs[..., None]
    got, expected = [], []
    for t, h in selected:
        idx = torch.tensor([t], device=f.q.device, dtype=torch.long)
        logits = score_block(q, qs, k, ks, idx)[h]
        valid = n - 8192 + t + 1
        length = (valid + 63) // 64 * 64
        answer = stable(logits[:, :length], val[:length, h]).to(f.q.dtype)
        sl = slice(8 * h, 8 * h + 8)
        actual = output[t, sl]
        unrepaired = ref[t, sl]
        den = torch.exp2(logits - 16.0).sum(-1).log2()
        unsafe = int(c.prepared[-1][1024 + h])
        item["rows"].append(
            dict(
                token=t,
                kv_head=h,
                log2_mass_min=float(den.min()),
                log2_mass_max=float(den.max()),
                unsafe_v=unsafe < valid,
                old_l2=distance(actual, unrepaired),
                effective_l2=distance(actual, answer),
                ideal_l2=distance(actual, physical[t, sl]),
            )
        )
        ref[t, sl] = answer
        got.append(actual)
        expected.append(answer)
    item["masked_l2"] = distance(torch.stack(got), torch.stack(expected))
    item["effective_l2"] = distance(output, ref)
    item["elements"] = ref.numel()
    assert item["masked_l2"] < 0.01 and item["effective_l2"] < 0.01
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, default=1014)
    parser.add_argument("--layers", type=int, nargs="+", default=[2])
    parser.add_argument("--keys", type=int, nargs="+", default=[8192])
    args = parser.parse_args()
    native = Native()
    proof = dict(binary=native.digest, stage=native.source, variant=args.variant, tests=[], verified=False)
    path = Path("rescue.json")
    for n in args.keys:
        for layer in args.layers:
            proof["tests"].append(test(native, args.variant, layer, n))
            path.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    assert any(t["tokens"] for t in proof["tests"]), "No actual fallback observed"
    proof["verified"] = True
    path.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
