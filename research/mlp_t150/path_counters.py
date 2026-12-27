"""Hardware counters for the actual local Prefill path, no TP link or second rank.

A frozen byte buffer from a second invocation stands in for the returned
wire tensor. Tests compute/data traffic only, never used to time communication.
"""

import torch
import micro as m
import candidate
import tp_float as fp


def packet(c):
    y = candidate.products(
        c, c.codes, c.scales, c.ids, None, torch.bfloat16, "dual_square", gate_mode=2
    )
    return fp.send(y, c.weights, 2, 32)


def measure(c):
    x = packet(c)
    y = x + x
    ref = fp.receive(x, y, 2, 32)
    for _ in range(2):
        assert torch.equal(ref, fp.receive(packet(c), y, 2, 32))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    test = fp.receive(packet(c), y, 2, 32)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.equal(ref, test)
    print("IXKN repeated local path matches", c.rank, c.chunk, c.layer, flush=True)


if __name__ == "__main__":
    args = m.arguments().parse_args()
    measure(m.prepare(m.load(args.rank, int(args.chunks))))
