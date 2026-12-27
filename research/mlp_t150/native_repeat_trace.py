"""Diagnostic only. Compare adjacent equal inputs inside one unmodified natural sampler.

Fingerprints of full Prefill tensors are computed on-device. Decode graph marks
copy all bytes of marked tensors and snapshots are compared in memory. No text,
activation, per-tensor fingerprint or token content is exported.
"""

from pathlib import Path
import json
import numpy as np
import torch
import triton
import triton.language as tl

last = None
prev = None
calls = 0
active = False
pre = []
post = []
offsets = []
env = None
end = 0


@triton.jit
def _signature(X, Y, N: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * 1024 + tl.arange(0, 1024)
    a = tl.load(X + i, i < N, 0).to(tl.int32)
    mixed = a ^ (i * 170954597)
    mixed = (mixed ^ (mixed >> 11)) * 155351
    # Two small diagnostics, not a proof of bitwise equality.
    tl.store(Y + pid * 2, tl.sum(a * 10007, 0))
    tl.store(Y + pid * 2 + 1, tl.sum(mixed ^ (mixed >> 9), 0))


def mark(name, t, decode):
    global env, end
    if decode:
        if torch.cuda.is_current_stream_capturing():
            if env is None:
                env = torch.empty(16 << 20, dtype=torch.uint8, device=t.device)
            data = t.contiguous().reshape(-1).view(torch.uint8)
            nxt = end + data.numel()
            assert nxt <= len(env)
            env[end:nxt].copy_(data)
            offsets.append((name, end, nxt))
            end = nxt
    elif active:
        data = t.contiguous().reshape(-1).view(torch.int32)
        n = data.numel()
        slices = triton.cdiv(n, 1024)
        y = torch.empty((slices, 2), device=t.device, dtype=torch.int32)
        _signature[(slices,)](data, y, n, num_warps=4)
        pre.append((name, y.sum(0, dtype=torch.int64)))


def begin():
    global calls, active
    calls += 1
    pre.clear()
    post.clear()
    active = calls > 2
    entry.clear()
    if active:
        install_entry()


def record():
    if active:
        assert env is not None and end
        post.append(env[:end].clone())


def finish(rank):
    global prev, active, last
    if not active:
        return
    active = False
    assert len(post) == 127
    keys = [k for k, *_ in offsets]
    count = len(keys) // 48
    names = keys[:count]
    assert count >= 8 and keys == names * 48, (len(keys), names)
    assert [key for key, _ in pre] == names * 192
    a = torch.stack([s for _, s in pre]).cpu().numpy().reshape(4, 48, count, 2)
    b = torch.stack(post).cpu().numpy()
    post.clear()
    pre.clear()
    taps = entry_compare()
    if calls % 2:
        prev = (a, b)
        return
    u, v = prev
    prev = None
    marks = np.any(a != u, axis=-1)
    first = np.argwhere(marks)

    def prior(avoid):
        for c, layer, i in first:
            if names[i] not in avoid:
                return [int(c), int(layer), names[i]]
        return None

    info = dict(
        sample_pair=(calls - 4) // 2,
        entry=taps,
        rank=rank,
        prefill_first=prior(()),
        prefill_first_logical=prior(
            ("sort", "expand", "xscale", "gate", "activation", "hscale")
        ),
        changed_segments={
            name: int(marks[:, :, i].sum()) for i, name in enumerate(names)
        },
        decode_first=None,
        decode_marked_bytes=end,
        decode_steps=len(b),
    )
    for t in range(len(b)):
        if np.array_equal(b[t], v[t]):
            continue
        for pos, (name, lo, hi) in enumerate(offsets):
            n = int(np.count_nonzero(v[t, lo:hi] != b[t, lo:hi]))
            if n:
                info["decode_first"] = [t, pos // count, name, n, hi - lo]
                break
        break
    path = Path("/reports") / f"stability-r{rank}.json"
    history = json.loads(path.read_bytes()) if path.exists() else []
    history.append(info)
    path.write_text(json.dumps(history))
    print(
        "REPEATED CONTROL",
        rank,
        info["sample_pair"],
        info["prefill_first"],
        info["decode_first"],
        flush=True,
    )


def tokens(ids, j):
    global last
    if j % 2 == 0:
        last = ids
    else:
        d = next((i for i, (x, y) in enumerate(zip(last, ids)) if x != y), None)
        path = Path("/reports") / "token-changes.json"
        values = json.loads(path.read_bytes()) if path.exists() else []
        values.append(d)
        path.write_text(json.dumps(values))
        last = None


# Additional Prefill-only diagnostic. Keep the unmodified class callable and
# its vLLM arguments. Do not write to the installed vLLM or intercept graph nodes.
entry = {}
anchor = None
registered = False


def install_entry():
    global registered
    if registered:
        return
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention as A

    old = A.forward

    def wrapper(self, *args, **kwargs):
        if not active or entry:
            return old(self, *args, **kwargs)

        # A 32K input splits into four equal 8192 steps. Inspect layer zero,
        # first chunk before any other attention or expert call.
        def put(label, data):
            entry[label] = data.detach().contiguous().clone()

        def before(layer, xs):
            put("normalized_input", xs[0])

        def before_rope(layer, xs):
            put("positions", xs[0])
            put("rope_in_q", xs[1])
            put("rope_in_k", xs[2])

        def after(label):
            def f(layer, xs, ys):
                if label == "qkv":
                    put("qkv", ys[0] if isinstance(ys, tuple) else ys)
                elif label == "rotary":
                    put("rotated_q", ys[0])
                    put("rotated_k", ys[1])
                else:
                    put(label, ys)

            return f

        listeners = [
            self.qkv_proj.register_forward_pre_hook(before),
            self.qkv_proj.register_forward_hook(after("qkv")),
            self.q_norm.register_forward_hook(after("q_norm")),
            self.k_norm.register_forward_hook(after("k_norm")),
            self.rotary_emb.register_forward_pre_hook(before_rope),
            self.rotary_emb.register_forward_hook(after("rotary")),
        ]
        try:
            return old(self, *args, **kwargs)
        finally:
            for tap in listeners:
                tap.remove()

    A.forward = wrapper
    registered = True


def entry_compare():
    global anchor
    if not entry:
        return {}
    assert entry["qkv"].shape == (8192, 2560)
    if calls % 2:
        anchor = dict(entry)
        return {}
    checks = {}
    assert entry.keys() == anchor.keys()
    for k, t in entry.items():
        p = anchor[k]
        unequal = p.view(torch.uint8) != t.view(torch.uint8)
        check = {
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "different_bytes": int(unequal.sum()),
        }
        if check["different_bytes"]:
            check["tokens"] = int(unequal.reshape(8192, -1).any(1).sum())
            if p.dtype == torch.bfloat16:
                a, b = p.float(), t.float()
                check["relative_l2"] = float((a - b).norm() / a.norm().clamp_min(1e-30))
        checks[k] = check
    anchor = None
    return checks
