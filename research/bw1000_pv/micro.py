"""Check native fragment coordinates, then compare register and streamed graph loops."""

import ctypes as c
import json
from pathlib import Path

import torch
from bench_five import paired


def case(probe, dtype, n, mode, blocks, depth, check_coords=False):
    size = 1 if dtype == torch.int8 else 2
    delta = int(mode == 2)
    k = 32 // size
    torch.manual_seed(2402 + n)
    a = torch.randint(-1, 2, (16, k), dtype=torch.int32, device="cuda")
    b = torch.randint(-1, 2, (n, 16, k), dtype=torch.int32, device="cuda")
    # group*16+lane -> (row=lane, depth=group*K/4).
    ap = a.view(16, 4, -1).transpose(0, 1).contiguous().view(-1).to(dtype)
    bp = b.view(n, 16, 4, -1).transpose(1, 2).contiguous().view(-1).to(dtype)
    if mode:
        bp = bp.repeat(256)
    if delta:
        bp = torch.cat((bp[:1], bp))[1:]
        ap = torch.cat((ap[:1], ap))[1:]
    out = torch.empty((blocks * 256, n, 4), device="cuda")

    def call():
        status = probe(
            ap.data_ptr(),
            bp.data_ptr(),
            out.data_ptr(),
            int(size == 1),
            n,
            blocks,
            depth,
            mode,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(status)
        return out

    if check_coords:
        expected = (a.float() @ b.float().transpose(-1, -2)) * (depth // k)
        actual = call()[:64].view(4, 16, n, 4).permute(2, 1, 3, 0).reshape(n, 16, 16)
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    return call


def main():
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert "gfx936" in prop.gcnArchName
    lib = c.CDLL("/work/micro.so")
    probe = lib.probe
    probe.argtypes = [c.c_void_p] * 3 + [c.c_int] * 5 + [c.c_void_p]
    probe.restype = c.c_int
    report = {"arch": prop.gcnArchName, "compute_units": prop.multi_processor_count, "measurements": []}
    blocks = 1280
    for mode in (0, 1, 2):
        for n in (1, 2, 4, 8):
            for d in (torch.int8, torch.float16):
                case(probe, d, n, mode, 2, 128, True)
            for k in (128, 8192) if mode == 0 else (4096,):
                fns = {
                    str(d).split(".")[-1]: case(probe, d, n, mode, blocks, k)
                    for d in (torch.int8, torch.float16)
                }
                stats, _ = paired(fns, rounds=11, burst=12 if k == 128 else 4)
                rate = {
                    t: 2 * blocks * 4 * 16 * (n * 16) * k / (us * 1e6)
                    for t, us in stats["median_us"].items()
                }
                item = {
                    "mode": ("resident", "stream", "stream_offset_one_element")[mode],
                    "N": n * 16,
                    "K": k,
                    "blocks": blocks,
                    "throughput_T": rate,
                    "ratio": rate["int8"] / rate["float16"],
                    **stats,
                }
                print(
                    item["mode"], n * 16, k, *(round(x, 2) for x in rate.values()), round(item["ratio"], 3)
                )
                report["measurements"].append(item)
    Path("micro.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
