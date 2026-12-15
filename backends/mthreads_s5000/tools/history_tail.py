"""Graph A/B using the same two native launches as the 32K last chunk."""
import json
import math
from pathlib import Path
import sys

import torch
import torch_musa

from history_build import digest, manifest
from quant_attention.benchmark import capture_graph, time_pair
from quant_attention.cache import view_reserved_kv_page
from quant_attention.reference import _fp16_pv_numerator
from quant_attention.tensors import QuantizedRows

WORK = Path("/work")
BACKEND = Path(__file__).resolve().parents[1]
HISTORY = BACKEND / "w8a8-prefill-history-cached-anchor.so"
TAIL = BACKEND / "w8a8-prefill-tail-shared-boundary.so"


def full_error(q, k, v, table, scale, actual):
    # CPU batches avoid a materialized [32,8192,32768] score matrix.
    ids = table[0, :512].long().cpu()
    if not ((ids >= 0) & (ids < k.codes.size(0))).all():
        raise RuntimeError("Expected the complete, contiguous-length 32K fixture")
    def logical(tensor):
        return tensor.cpu().index_select(0, ids).flatten(0, 1)
    keys, ks = logical(k.codes), logical(k.scales)
    values, vs = logical(v.codes), logical(v.scales)
    codes, qs = q.codes.cpu(), q.scales.cpu()
    cols = torch.arange(32768)
    err = norm = 0.0
    for head in range(32):
        kv = head // 8
        key = keys[:, kv].float().contiguous().T
        value = (values[:, kv].float() * vs[:, kv, None]).half().float()
        for start in range(0, 8192, 256):
            rows = slice(start, start + 256)
            # 128 signed-byte products fit exactly in FP32.
            scores = (codes[rows, head].float() @ key) * (qs[rows, head, None] * ks[:, kv])
            scores *= scale * math.log2(math.e)
            scores.masked_fill_(cols > (24576 + torch.arange(start, start + 256))[:, None], -torch.inf)
            num = _fp16_pv_numerator(scores[None, None], value[None, None], vs[:, kv][None, None],
                                     64, None, False, True, torch.float16)[0, 0]
            den = torch.exp2(scores - scores.amax(-1, keepdim=True)).sum(-1, keepdim=True)
            ref = (num / den).bfloat16().float()
            err += (actual[rows, head].float() - ref).square().sum().item()
            norm += ref.square().sum().item()
        print("checked heads", head + 1, flush=True)
    return math.sqrt(err / norm)


def main():
    import os
    lock = json.loads((BACKEND / "baselines/qwen3-30b-20261206/runtime-lock.json").read_text())
    os.environ.update(lock["runs"]["w8a8"]["env"])
    from backends.mthreads_s5000 import native_prefill_experiment as native
    torch.musa.set_device(0)
    torch.set_num_threads(8)
    build = manifest(WORK)
    if build != json.loads((WORK / "build.json").read_text()):
        raise SystemExit("Rebuild after editing the source")
    h = torch.load("/input.pt", map_location="cpu", weights_only=True)
    device = "musa:0"
    raw = torch.zeros((2, h["page_capacity"], 64, 4, 128), dtype=torch.bfloat16, device=device)
    k = view_reserved_kv_page(raw[0], 8, head_major=True)
    v = view_reserved_kv_page(raw[1], 8, transpose=True)
    for x, key in ((k, "k"), (v, "v")):
        ids = h["page_ids"].to(device)
        x.codes.index_copy_(0, ids, h[key].to(device))
        x.scales.index_copy_(0, ids, h[key + "_scale"].to(device))
    q = QuantizedRows(h["q"][-8192:].to(device), h["q_scale"][-8192:].to(device), 128, 8)
    table, lengths, offsets = (h[key].to(device) for key in ("table", "lengths", "offsets"))
    assert int(lengths.item()) == 32768 and tuple(q.codes.shape) == (8192, 32, 128)
    scale = h["softmax_scale"]

    def capture(path):
        native.history_candidate = str(path)
        native.history_binaries.clear()
        out = torch.empty_like(q.codes, dtype=torch.bfloat16)
        def launch():
            if not native.prefill_paged_attention(q, k, v, table, lengths, offsets, out, 32768, scale):
                raise RuntimeError("Native Attention declined the fixture")
            return out
        launch()
        if native.history_binaries.get(32768) != [digest(path), digest(TAIL)]:
            raise RuntimeError("History and causal tail dispatch mismatch")
        graph, _ = capture_graph(torch.musa, launch)
        graph.replay()
        saved = out.clone()
        graph.replay()
        if not torch.equal(out, saved):
            raise RuntimeError("Unstable graph replay")
        return graph, out

    control, a = capture(HISTORY)
    candidate, b = capture(WORK / "candidate.so")
    timing = time_pair(torch.musa, control.replay, candidate.replay, 6, 23)
    error = full_error(q, k, v, table, scale, b.cpu())
    result = dict(build=build, control=digest(HISTORY), tail=digest(TAIL), gpu=sys.argv[1],
                  elements=b.numel(), pytorch_l2=error, matches_control=torch.equal(a, b),
                  graph_ms=dict(control=timing["fp16"], candidate=timing["low_bit"]))
    print(result)
    if not 0 <= error < 0.01:
        raise SystemExit("Failed PyTorch L2")
    (WORK / "attention.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
