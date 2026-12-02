"""Adapt the C8 MIX launch to INT8 V and two K1024 buffers per Cube site."""

from hashlib import sha256

import torch
from triton.compiler.compiler import CompiledKernel

from verify_full import MEASURED_PREFIX


MODE = "paged_int8_pv"
BAND = 1024
SITES = 24
SCORE_BYTES = 128 * BAND
PARTIAL_BYTES = 128 * 128 * 2
WORKSPACE_BYTES = SITES * 2 * (2 * SCORE_BYTES + PARTIAL_BYTES)
DIAGNOSTIC_BYTES = 128 * 32 + 2 * 4 * 32
TRACE_BYTES = 2 * 16 * 64


class PagedInt8PVLink:
    def __init__(self, link, value, scale, trace=False):
        assert value.dtype == torch.int8 and value.is_contiguous()
        assert value.shape[1:] == (2, 4, 512, 32)
        assert scale.shape == (2, 128) and scale.dtype == torch.bfloat16 and scale.is_contiguous()
        self.link = link
        self.value = value.view(torch.bfloat16)
        self.scale = scale.view(torch.float32)
        self.trace = trace
        trace_bytes = TRACE_BYTES if trace else 0
        self.workspace = torch.empty(WORKSPACE_BYTES + DIAGNOSTIC_BYTES + trace_bytes,
                                     dtype=torch.int8, device=value.device)
        q = torch.arange(256, dtype=torch.int32).unsqueeze(-1)
        k = torch.arange(BAND, dtype=torch.int32)
        self.phase = ((((19 * q + 151 * k) & 255).float() + .5) / 256 - .5).npu().view(torch.bfloat16)
        self.launches = 0

    def __getitem__(self, grid):
        assert grid == (128, 8, 1), grid

        def run(q, k, v, scale, words, descriptors, lengths, offsets,
                scores, probabilities, output, flags, numerator, *params, **kwargs):
            link = self.link
            if link.binary is None:
                compiled = link.original.warmup(
                    q, k, v, scale, words, descriptors, lengths, offsets, scores, probabilities,
                    output, flags, numerator, *params, grid=grid, **kwargs)
                assert sha256(compiled.asm["npubin"]).hexdigest() == MEASURED_PREFIX
                meta = {name: path for name, path in compiled.metadata_group.items() if name.endswith(".json")}
                meta[link.binary_path.name] = str(link.binary_path)
                link.binary = CompiledKernel(compiled.src, meta, link.binary_id)
            link.binary[(SITES, 1, 1)](
                q, k, self.value, scale, self.scale, descriptors, lengths, offsets,
                self.workspace, self.phase, output, flags, numerator, *params)
            self.raw_flags = flags
            self.launches += 1

        return run
