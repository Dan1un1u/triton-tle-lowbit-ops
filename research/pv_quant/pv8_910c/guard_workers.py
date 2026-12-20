"""Distribute only the guarded output repair on Ascend 910C.

The packed word per 32 tasks is still used by the descriptor and Q/K/V
preparation. Only the outer skip of the final repair kernel is disabled
at narrower spans. The two original per-task checks remain authoritative.
"""

from contextlib import contextmanager
from unittest.mock import patch

import torch


def make_workers(shared, span):
    if span not in (1, 2, 4, 8, 16):
        raise ValueError("Expected a proper subdivision of 32")
    # Persist on the shared object, including across graph replays.
    if not hasattr(shared, "pv_worker_gates"):
        shared.pv_worker_gates = {}
    gates = shared.pv_worker_gates
    if span not in gates:
        gates[span] = torch.ones(
            1024 // span, device=shared.handoff_scale.device, dtype=torch.int32
        )
    return gates[span]


@contextmanager
def distribute(shared, span, count=None):
    if span == 32:
        yield
        return
    gates = make_workers(shared, span)
    tail = shared.module.token_prefill_grouped_output
    assert shared.entry.__globals__["token_prefill_grouped_output"] is tail

    class Narrower:
        def __getitem__(self, grid):
            assert tuple(grid) == (32,)
            launch = tail[(gates.numel(),)]

            def call(enabled, *args, **kwargs):
                assert enabled.shape == (32,) and enabled.dtype == gates.dtype
                assert kwargs["SPAN"] == 32 and kwargs["JOINED"]
                assert args[-1] == 1024 and args[-2] is False
                assert gates.numel() * span == args[-1]
                kwargs["SPAN"] = span
                if count is not None:
                    count.append(span)
                return launch(gates, *args, **kwargs)

            return call

    with patch.object(shared.module, "token_prefill_grouped_output", Narrower()):
        yield
