"""Production-shaped frozen operator arms on a reversed physical page table."""

from pathlib import Path

import torch
from attention_wave_schedule_probe import issue
from attention_wave_steady_probe import load_library, vendor_runner
from bench_five import paired
from bw1000_wave_packing import pack_wave_pages
from fixtures import check_cache, request

from backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages,
    MatrixValuePages,
    quantize_prefill_query,
    write_prefill_kv,
)
from quant_attention.cache import allocate_paged_kv, view_reserved_kv_page
from quant_attention.prefill_layout import complete_geometry


def distance(x, y):
    """Full output norm ratio. No tolerance based on a sampled subset."""
    delta = torch.linalg.vector_norm(x.float() - y.float()).item()
    den = torch.linalg.vector_norm(y.float()).item()
    if not den:
        return 0.0 if delta == 0 else float("inf")
    return delta / den


class Fixture:
    def __init__(self, layer=47, keys=32768, dtype=torch.float16, vendor=True):
        self.layer, self.keys, self.dtype = layer, keys, dtype
        self.raw = q, k, v = request(layer, keys, dtype)
        self.q, self.k, self.v = q, k, v
        self.pages = pages = keys // 64
        self.table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=q.device)[None, :]
        self.slots = (self.table.T * 64 + torch.arange(64, device=q.device)[None, :]).reshape(-1).long()
        self.length = torch.tensor([keys], dtype=torch.int32, device=q.device)
        self.offsets = torch.tensor([0, 8192], dtype=torch.int32, device=q.device)
        self.geometry = self.check()
        # Historical FP16 replay has contiguous pages. Exercise the production
        # page spans and scale offsets as well in the BF16 interface checks.
        if dtype == torch.bfloat16:
            key, val = (
                view_reserved_kv_page(torch.empty((pages, 64, 4, 128), dtype=dtype, device=q.device), 8)
                for _ in range(2)
            )
        else:
            key, val = allocate_paged_kv(pages, 64, 4, 128, 128, bits=8, device=q.device)
        self.key = MatrixKeyPages(key.codes, key.scales, 128, 8, page_strided=True)
        self.val = MatrixValuePages(val.codes, val.scales, 128, 8, page_strided=True)
        self.extend(keys)
        self.q8 = self.encode()
        self.cache_check = check_cache(*self.raw, self.q8, self.key, self.val, self.table)
        self.control_var = 123 if keys == 32768 else 124
        lib = "fragment-pairs" if self.control_var == 123 else "token-query"
        self.lib, self.entry = load_library(Path(f"/work/libbw1000-attention-wave-{lib}.so"))
        self.frozen_out = torch.empty_like(q)
        self.operands = self.pack(self.q8)
        self.vendor = (
            vendor_runner(q, k, v, self.slots, self.table, self.length, self.offsets) if vendor else None
        )

    def check(self):
        return complete_geometry(self.table, self.length, self.offsets, self.keys, 8192, 64, self.pages)

    def extend(self, n=8192):
        write_prefill_kv(
            self.k[-n:],
            self.v[-n:],
            self.slots[-n:],
            self.key,
            self.val,
            row_tile=32,
            value_mmac_layout=True,
        )

    def encode(self):
        return quantize_prefill_query(self.q, row_tile=32)

    def pack(self, q8):
        return pack_wave_pages(
            q8,
            self.key,
            self.val,
            self.table,
            self.length,
            self.keys,
            permuted_keys=True,
            transpose_scales=False,
            value_mmac_layout=True,
            paired_value=self.control_var == 123,
            token_major_query=self.control_var == 124,
        )

    def frozen(self, append):
        if append:
            self.extend()
            ops, geo = self.pack(self.encode()), self.check()
        else:
            ops, geo = self.operands, self.geometry
        issue(self.entry, ops, geo, self.frozen_out, None, 8192, self.keys, self.control_var, self.dtype)
        return self.frozen_out

    def controls(self):
        controls = {"frozen_ready": lambda: self.frozen(False), "frozen_full": lambda: self.frozen(True)}
        if self.vendor is not None:
            controls.update(vendor_full=self.vendor[0], vendor_ready=self.vendor[1])
        return controls

    def profile(self, rounds=7):
        # Disaggregate with independent graph replays; do not infer time from
        # subtracting medians of launches with different occupancy.
        arms = dict(
            self.controls(),
            cache_update=lambda: self.write_only(),
            q_encode=lambda: self.encode().codes,
            page_pack=lambda: self.pack(self.q8)[-1],
        )
        times, _ = paired(arms, burst=2, rounds=rounds)
        return dict(
            keys=self.keys,
            layer=self.layer,
            dtype=str(self.dtype),
            variant=self.control_var,
            mismatches=self.cache_check,
            **times,
        )

    def write_only(self):
        self.extend()
        return self.key.codes


if __name__ == "__main__":
    import json

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    results = []
    use_capture = Path("/cases/inputs.json").exists()
    for n in (16384, 24576, 32768) if use_capture else (32768,):
        for d in (torch.float16, torch.bfloat16):
            f = Fixture(47, n, d, vendor=True)
            result = f.profile()
            print(n, d, result["median_us"])
            results.append(result)
            del f
            Path("breakdown.json").write_text(json.dumps(results, indent=2) + "\n")
