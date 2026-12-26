"""16 KiB K/V slab. Require every bit before benchmarking either staging path."""

import ctypes as c
import json
from pathlib import Path

import torch
from bench_five import paired
from pv_stage import Native


def main():
    torch.manual_seed(26)
    lib = Native()
    fn = lib.lib.bw_copy
    fn.restype = c.c_int
    fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
    out = dict(binary=lib.digest, tests=[])
    for n in (1, 2048, 16384):
        src = torch.randperm(4096 * n, device="cuda", dtype=torch.int32)
        y = torch.empty_like(src)

        def move(mode=0):
            err = fn(src.data_ptr(), y.data_ptr(), n, mode, torch.cuda.current_stream().cuda_stream)
            assert not err
            return y

        for m in (0, 1):
            y.fill_(-1)
            z = move(m)
            assert torch.equal(z, src), (m, n, int((z != src).sum()))
        t, _ = paired({"vgpr": move, "direct": lambda: move(1)}, burst=4, rounds=13)
        print(n, t["median_us"], flush=True)
        out["tests"].append(dict(blocks=n, bytes=n * 16384, bit_equal=True, timing=t))
    Path("copy.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
