"""Balance guarded recovery tasks without host reads of the active count."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

GENERATED = "487cdeb7c7018c8bbc999cc420fb792765c25de2a0d4b386bc4638a5723b5945"


def get_kernel(shared):
    if not hasattr(shared, "pv_ordered_kernel"):
        path = Path(__file__).with_name("private_repair.py")
        body = path.read_bytes()
        assert sha256(body).hexdigest() == GENERATED
        space = dict(vars(shared.module))
        exec(compile(body, str(path), "exec"), space)
        shared.pv_ordered_kernel = space["ordered_repair"]
        shared.pv_queue_ids = torch.arange(
            1024, dtype=torch.float32, device=shared.handoff_scale.device
        )
    return shared.pv_ordered_kernel


def queue(ids, flags):
    assert flags.shape == (1024, 2) and flags.dtype == torch.int32
    # Exact FP32 integers in [0, 2047]. A task enters the list iff either
    # of its two validity bits is zero. Equal priorities are impossible.
    accepted = flags.float().amin(dim=1)
    count = 1024 - accepted.sum(dim=0, keepdim=True)
    keys = torch.add(ids, accepted, alpha=1024)
    values = torch.sort(keys, dim=0).values
    return values.to(torch.int32), count.to(torch.int32)


@contextmanager
def ordered(shared, workers, count):
    assert workers in (24, 48)
    kernel = get_kernel(shared)
    assert shared.entry.__globals__["token_prefill_grouped_output"] is shared.module.token_prefill_grouped_output

    class Ordered:
        def __getitem__(self, grid):
            assert tuple(grid) == (32,)
            launch = kernel[(workers,)]

            def run(enabled, *args, **kwargs):
                assert args[-1] == 1024 and kwargs["SPAN"] == 32
                flags = args[16]
                assert enabled.shape == (32,) and kwargs["JOINED"] and args[-2] is False
                ids, n = queue(shared.pv_queue_ids, flags)
                kwargs["SPAN"] = workers
                count.append(workers)
                return launch(ids, n, *args, **kwargs)

            return run

    with patch.object(shared.module, "token_prefill_grouped_output", Ordered()):
        yield
