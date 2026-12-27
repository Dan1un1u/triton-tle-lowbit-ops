"""Optional sensitivity control. Never loaded by the primary benchmark.

In the fresh diagnostic process only, pass inplace=False to the same selected
RoPE implementation during Prefill. Leave the already captured Decode graph
intact. Record the number of calls that reached the selected implementation.
"""

from pathlib import Path
import importlib
import json

counts = []
observed = 0
old = None


def begin():
    global old, observed
    observed = 0
    if old is not None:
        return
    mod = importlib.import_module("vllm_fl.ops.rotary_embedding")
    old = mod._rotary_embedding

    def forward(*args, **kwargs):
        global observed
        if len(args) >= 3 and args[1].shape[0] == 8192:
            assert len(args) == 8 and not kwargs and args[-1] is True
            assert args[1].shape == (8192, 16, 128) and args[2].shape == (8192, 2, 128)
            out = old(*args[:-1], False)
            assert all(y.data_ptr() != x.data_ptr() for x, y in zip(args[1:3], out))
            observed += 1
            return out
        return old(*args, **kwargs)

    mod._rotary_embedding = forward


def finish(rank):
    assert observed == 192, ("missed RoPE on Prefill", observed)
    counts.append(observed)
    (Path("/reports") / f"separate-r{rank}.json").write_text(json.dumps(counts))
