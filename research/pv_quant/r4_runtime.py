"""One isolated model process per arm. No changes to Decode or the W8 control."""

from pathlib import Path
import re

import torch

import r4_kernels as kernels
from r4_weights import signs

_bank = {}
_active = False
_calls = [0] * 48


def begin(worker, rotation):
    global _names, _rotation, _signs, _active
    assert not _active and worker.rank in (0, 1)
    if not _bank:
        _names = {
            id(layer): name for name, layer in worker.model_runner.model.named_modules()
        }
        _rotation = rotation
        _signs = signs(rotation, worker.rank).cuda()
        for layer in range(48):
            path = Path("/r4_weights") / f"{layer}-{worker.rank}.pt"
            item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            assert item["s"].shape == (128, 2048) and item["s"].dtype == torch.float32
            assert torch.isfinite(item["s"]).all() and (item["s"] >= 0).all()
            if "rotation" in item:
                assert (item["rotation"], item["layer"], item["rank"]) == (
                    rotation,
                    layer,
                    worker.rank,
                )
            _bank[layer] = (
                kernels.relayout(item["p"].cuda()),
                item["s"].contiguous().cuda(),
            )
        torch.cuda.synchronize()
    assert rotation == _rotation and len(_bank) == 48
    _calls[:] = [0] * 48
    _active = True


def active():
    return _active


def project(layer, gate_up, sizes, routes):
    assert _active and gate_up.shape == (8192 * 8, 768)
    name = _names.get(id(layer), getattr(layer, "prefix", ""))
    idx = int(re.search(r"layers\.(\d+)\.", name).group(1))
    p, sw = _bank[idx]
    a, sa = kernels.direct(gate_up, _rotation, _signs, 1, 1, 1)
    result = kernels.down(a, p, sa, sw, sizes, routes, (3, 64, 256, 4, 1, 1, 1))
    _calls[idx] += 1
    return result


def finish():
    global _active
    assert _active and _calls == [4] * 48, _calls
    _active = False
    return dict(rotation=_rotation, calls=sum(_calls), per_layer=_calls.copy())
