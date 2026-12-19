"""GPU contract checks: arbitrary physical pages and exact causality on a real query block."""

import json
import sys

import torch
from head import Replay
from online import FROZEN_HASH, base, make


@torch.inference_mode()
def check(arm, context, rank, layer):
    o = Replay(context, rank, layer)
    # Capture the same graph over mutable physical cache storage.
    graphs, _, y, bits, _ = make(o, arm)
    graphs["total"].replay()
    expected = y.clone()
    assert not bits.any() and torch.isfinite(expected).all()
    # Scatter logical pages into a nontrivial, deterministic physical order.
    gen = torch.Generator().manual_seed(82716 + rank + layer)
    perm = torch.randperm(o.p, generator=gen, device="cpu").to("cuda")
    assert not torch.equal(o.table.long(), perm)
    inv = perm.argsort()
    for arr in o.raw:
        arr.copy_(arr.index_select(0, inv))
    o.table.copy_(perm.int())
    graphs["total"].replay()
    assert not bits.any()
    assert torch.equal(expected, y), "PV depends on physical page order"
    # Modify only V. Physical V layout is [page, KV head, channel, key].
    # Keep all quantization scales unchanged, including on the touched page.
    # The first cut lands inside a causal page. The second is on a page boundary.
    cuts = []
    for cut in (4107, 128):
        t = context - 8192 + cut
        logical = o.raw[1].index_select(0, perm)
        logical[t // 128, :, :, t % 128 :].neg_()
        logical[t // 128 + 1 :].neg_()
        o.raw[1].copy_(logical.index_select(0, inv))
        graphs["total"].replay()
        assert not bits.any() and torch.isfinite(y).all()
        before = int((y[:cut] != expected[:cut]).sum())
        after = int((y[cut:] != expected[cut:]).sum())
        assert before == 0 and after > 0, (before, after)
        cuts.append({"cut": cut, "prefix_mismatches": before, "suffix_changes": after})
        o.raw[1].copy_(o.d["v"].to("cuda").index_select(0, inv))
    print(
        json.dumps(
            {
                "arm": arm,
                "context": context,
                "rank": rank,
                "layer": layer,
                "permutation_exact": True,
                "cuts": cuts,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    assert base.SOURCE_SHA256 == FROZEN_HASH
    torch.set_num_threads(6)
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[2:]:
            for arm in sys.argv[1].split(","):
                check(arm, *map(int, spec.split(",")))
