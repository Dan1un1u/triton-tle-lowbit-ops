"""Diagnostic shadow pages for prefill only. Optional Decode handover lives in kv_decode."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from kv_910 import encode, tables

CANDIDATES = {"full_ak": "k", "full_av": "v", "full_akv": "kv"}
WRITES = Counter()
PAGES = {}


@lru_cache(None)
def pinned(rank):
    return tables(Path(__file__).parent, rank)


def apply(o, inputs, arm, layer, ctx, base):
    mode = CANDIDATES[arm]
    query, k, v = inputs
    assert query.shape == (8192, 16, 128) and k.shape == v.shape == (8192, 2, 128)
    assert o.transposed and ctx == 8192 * (1 + WRITES[layer])
    sk, sv = (s[layer] for s in pinned(torch.distributed.get_rank()))
    k0, v0, ks, vs = o.raw
    idx = o.table[0, o.p - 64 : o.p].long()
    if "k" in mode:
        q = query.float().view(8192, 2, 8, 128) * sk[:, None, :]
        q = base.quantize_prefill_query(q.reshape(8192, 16, 128))
        o.q, o.qs = q.codes, q.scales
        if (layer, "k") not in PAGES:
            PAGES[layer, "k"] = k0.new_empty(k0.shape)
        k0 = PAGES[layer, "k"]
        k0.index_copy_(0, idx, encode(k, sk).view(64, 128, 2, 128))
        ks = torch.ones_like(ks, memory_format=torch.contiguous_format)
    if "v" in mode:
        if (layer, "v") not in PAGES:
            PAGES[layer, "v"] = v0.new_empty((v0.size(0), 2, 128, 128))
        v0 = PAGES[layer, "v"]
        v0.index_copy_(
            0, idx, encode(v, sv).view(64, 128, 2, 128).permute(0, 2, 3, 1).contiguous()
        )
        vs = torch.ones_like(vs, memory_format=torch.contiguous_format)
    o.raw = k0, v0, ks, vs
    WRITES[layer] += 1
    return sv if "v" in mode else None
