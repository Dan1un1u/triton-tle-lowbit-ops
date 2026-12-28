"""Per-worker memory accounting. Only loaded for dedicated, untimed replays."""

import json
import sys

import torch


def sample():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "device_total": int(total),
        "device_free": int(free),
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
    }


before = None


def begin():
    global before
    assert before is None
    before = sample()
    torch.cuda.reset_peak_memory_stats()


def end(out, codec, rank, index):
    global before
    assert before is not None
    after = sample()
    from tp_modes import COLUMNS

    if codec in COLUMNS:
        assert "seq_path" not in sys.modules and "owner_split" not in sys.modules
        slots = sys.modules["tp_concurrent"].pair_slots
        n_layers, weights = 0, 0
    elif codec == "seq48wide":
        seq = sys.modules["seq_path"]
        slots = seq.peer_slots
        n_layers = len(seq.mirror)
        weights = sum(
            t.numel() * t.element_size()
            for _, other in seq.mirror.values()
            for t in other
        )
        assert n_layers == 48 and weights == seq.copied
    else:
        raise ValueError(codec)
    assert slots.rank == rank
    row = dict(
        codec=codec,
        rank=rank,
        request=index,
        before=before,
        after=after,
        peer_weight_layers=n_layers,
        peer_weight_bytes=weights,
        prefill_ipc_bytes=2 * 2 * slots.words,
    )
    for name in ["allocated", "reserved"]:
        assert after["peak_" + name] >= max(before[name], after[name])
    (out / f"memory-{rank}-{index}.json").write_text(json.dumps(row))
    before = None
