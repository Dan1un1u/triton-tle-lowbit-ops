"""Collect local counters on either token partition, with the exact engine kernels.

AllGather data movement is intentionally absent. For the final inflate instruction
we supply a twice-repeated payload prepared offline. No duration here includes TP.
"""

import torch
import micro as m
import seq_path
import seq_down


def parameters(c):
    return c.w13_weight, c.w13_weight_scale, c.w2_weight, c.w2_weight_scale


def trial(rank, chunk, late=False):
    x, z = m.load(0, chunk), m.load(1, chunk)
    for name in ("codes", "scales", "ids", "weights"):
        assert torch.equal(getattr(x, name), getattr(z, name))
    a, b = parameters(x), parameters(z)
    h = x.weights.view(2, 32768)[rank]
    packet = torch.empty(10747904, device=h.device, dtype=torch.uint8)
    out = torch.empty((8192, 2048), device=h.device, dtype=torch.bfloat16)

    def payload():
        y = seq_path.selected(x.codes, x.scales, x.ids, rank, a, b, late=late)
        seq_down._pair_reduce[(16384,)](
            y, h, packet, 16, 32, True, True, num_warps=4, enable_fp_fusion=False
        )
        return packet

    full = torch.cat([payload()] * 2)

    def run():
        payload()
        seq_down._inflate[(16384,)](full, out, 32, 32, num_warps=4)

    run()
    ref = out.clone()
    packet.zero_()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.equal(packet, full[: packet.numel()]) and torch.equal(ref, out)
    print("LOCAL_SEQUENCE_COUNTERS", rank, chunk, x.layer)


if __name__ == "__main__":
    parser = m.arguments()
    parser.add_argument("--late", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        trial(args.rank, int(args.chunks), args.late)
