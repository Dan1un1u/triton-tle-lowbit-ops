"""Worker-only prefill fingerprints and isolated replay. No tensor contents are saved."""

import hashlib
import torch

ACTIVE = False
DATA = {}
LAYERS = (0, 1, 2, 47)


def sig(x):
    t = x.detach().to("cpu").contiguous()
    return hashlib.sha256(t.view(torch.uint8).numpy().data).hexdigest()


def arm(start):
    global ACTIVE
    if start:
        assert not ACTIVE
        DATA.clear()
        ACTIVE = True
        return {}
    assert ACTIVE
    torch.npu.synchronize()
    ACTIVE = False
    assert sorted(DATA) == list(LAYERS)
    for i in LAYERS:
        assert {
            "kv",
            "attention",
            "routes",
            "expert_input",
            "folded",
            "down_f32",
            "down_bf16",
        } <= DATA[i].keys()
    return {str(k): dict(v) for k, v in DATA.items()}


def cache(layer, state, output):
    if not ACTIVE or layer not in LAYERS:
        return
    assert layer not in DATA and output.numel() == 32768 * 16 * 128
    DATA[layer] = {"kv": [sig(t[:64]) for t in state.packed], "attention": sig(output)}


def delta(a, b):
    """Full 32768 x 2048 comparison. Bound temporary host memory by using slices."""
    import numpy as np

    assert a.shape == b.shape == (32768, 2048) and a.dtype == b.dtype == torch.float32
    prev = a.cpu()
    new = b.cpu()
    prev16 = a.bfloat16().cpu()
    new16 = b.bfloat16().cpu()
    counts = [0, 0]
    num = [0.0, 0.0]
    den = [0.0, 0.0]
    peak = [0.0, 0.0]
    for j, (left, right) in enumerate(((prev, new), (prev16, new16))):
        for x, y in zip(left.split(512), right.split(512), strict=True):
            x, y = x.float().numpy(), y.float().numpy()
            diff = x - y
            counts[j] += int(np.count_nonzero(diff))
            peak[j] = max(peak[j], float(np.max(np.abs(diff))))
            num[j] += float(np.sum(diff * diff, dtype=np.float64))
            den[j] += float(np.sum(x * x, dtype=np.float64))
        assert np.isfinite(num[j]) and den[j] > 0 and np.isfinite(den[j])
    return dict(
        changed=counts, peak=peak, l2=[(x / y) ** 0.5 for x, y in zip(num, den)]
    )


def down(
    layer,
    dispatcher,
    launch,
    mode,
    x,
    w,
    rows,
    scale,
    plan,
    ids,
    acc,
    output,
    counts,
    probs,
    assignments,
):
    if not ACTIVE or layer not in LAYERS:
        return
    assert mode == "half" and layer in DATA and "down_f32" not in DATA[layer]
    entry = DATA[layer]
    entry.update(
        routes=[sig(counts), sig(probs), sig(assignments)],
        expert_input=sig(x),
        folded=[sig(rows), sig(ids)],
        down_f32=sig(acc),
        down_bf16=sig(output),
    )
    if layer in (0, 2):
        # Same exact input buffers, alternate output only. Do not return the
        # second launch to the model. The real result remains untouched.
        checks = entry["replays"] = []
        repeat = torch.empty_like(acc)
        for _ in range(2):
            repeat.zero_()
            launch(dispatcher, mode, x, w, rows, scale, plan, ids, repeat)
            checks.append(delta(acc, repeat))
        assert sig(acc) == entry["down_f32"] and sig(output) == entry["down_bf16"]
