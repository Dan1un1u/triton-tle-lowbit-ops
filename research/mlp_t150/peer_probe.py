"""Can local streams overlap real Down with a 32 MiB die-to-die transfer?
Diagnostic in one process using only the two visible devices. Does not change vLLM.
"""

import ctypes as C
from statistics import median
import torch
from micro import load, setup, prepare, graph, arguments, reduce, dump
from candidate import project_down


rt = C.CDLL("libcudart.so")


def require(code):
    if code:
        raise RuntimeError(code)


def copy_peer(destination, source, stream):
    assert source.device != destination.device and source.dtype == destination.dtype
    assert (
        source.shape == destination.shape
        and source.is_contiguous()
        and destination.is_contiguous()
    )
    assert stream.device == source.device
    with torch.cuda.stream(stream):
        destination.copy_(source, non_blocking=True)


def setup_devices():
    assert torch.cuda.device_count() == 2
    devices = []
    for i in (0, 1):
        torch.cuda.set_device(i)
        assert torch.cuda.can_device_access_peer(i, 1 - i)
        x = prepare(load(i, 3))
        c = setup(x)
        g, result = graph(
            lambda: reduce(
                c,
                project_down(
                    c, c.q, c.s, c.routes, c.counts, torch.bfloat16, "dual_wide"
                ),
            )
        )
        assert torch.equal(result, c.out)
        read = c.out.clone()
        write = torch.empty_like(read)
        calc, transfer = torch.cuda.Stream(), torch.cuda.Stream()
        torch.cuda.synchronize()
        devices.append((g, result, read, write, calc, transfer))
    return devices


def main():
    args = arguments().parse_args()
    dev = setup_devices()
    for i in range(2):
        torch.cuda.set_device(i)
        dev[i][3].copy_(dev[1 - i][2], non_blocking=False)
    times = {k: [[], []] for k in ("copy", "down", "serial", "async")}
    for rep in range(args.repeats + 3):
        for mode in times:
            chain = []
            for i, (g, result, read, write, calc, transfer) in enumerate(dev):
                torch.cuda.set_device(i)
                start = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(calc):
                    start.record()
                    if mode in ("copy", "async"):
                        transfer.wait_stream(calc)
                    if mode != "down":
                        copy_peer(
                            dev[1 - i][3], read, calc if mode == "serial" else transfer
                        )
                    if mode != "copy":
                        g.replay()
                    if mode in ("copy", "async"):
                        calc.wait_stream(transfer)
                    finish.record()
                chain.append((start, finish))
            for i, (a, b) in enumerate(chain):
                torch.cuda.set_device(i)
                b.synchronize()
                if rep >= 3:
                    times[mode][i].append(a.elapsed_time(b))
    for i in (0, 1):
        torch.cuda.set_device(i)
        assert torch.equal(dev[i][3], dev[1 - i][2].to(i))
    print("RESULT", {k: [round(median(t), 5) for t in v] for k, v in times.items()})
    dump(dict(ms=times))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
