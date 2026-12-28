"""IXKN for token ownership, including real peer data in *local* buffers.

Precompute both token partitions on the selected device, then replay just one.
Both endpoints' operands and address strides are real, fences and fabric are
absent. Only dual-rank end-to-end traces can measure waiting and link time.
"""

import torch
import order
import micro
import seq_path
import tp_modes
import owner_split
from seq_counters import parameters


class LocalBuffers:
    words = 8192 * 2048

    def __init__(self, slots, rank):
        self.rank = rank
        self.cursor = 0
        self.buffers = [(a[rank], a[1 - rank]) for a in slots]

    @staticmethod
    def fence():
        pass  # No concurrent execution: peer *inputs* are prepared in advance.


def run(rank, chunk, slab=None):
    x, y = micro.load(0, chunk), micro.load(1, chunk)
    for field in ("ids", "codes", "scales", "weights"):
        assert torch.equal(getattr(x, field), getattr(y, field))
    dev = x.codes.device
    params = parameters(x), parameters(y)
    assert torch.equal(params[0][3], params[1][3])
    slots = torch.zeros((2, 2, LocalBuffers.words), device=dev, dtype=torch.bfloat16)
    pairs = [LocalBuffers(slots, j) for j in (0, 1)]
    ids = x.ids.view(2, 4096, 8)
    w = x.weights.view(2, 32768)
    hot = torch.arange(128, device=dev, dtype=torch.int32)

    def local(j, inspect=False):
        p = pairs[j]
        assert p.cursor == 0
        a, b, ix, dp = owner_split.run(
            p,
            x.codes,
            x.scales,
            ids[j],
            params[j],
            params[1 - j],
            hot,
            mode=tp_modes.gate_policy("seq48wide"),
        )
        args = (a, params[0][2], params[1][2], b, params[0][3], ix, *dp)
        if slab is None:
            out = seq_path.DownInputs(args, None).run(p, w[j], "seq48wide")
        else:
            import seq_pitch

            out = seq_pitch.run(p, args, w[j], slab)
        if inspect:
            _, _, _, q, scale, _, original = seq_path.selected(
                x.codes, x.scales, x.ids, j, *params, debug=True, late=True
            )
            for new, old in ((ix, original), (a, q), (b, scale)):
                assert torch.equal(new, old)
        return out

    for j in (0, 1):
        _, i, _, (gp, _) = order.sort(ids[j], 256, 1, True, 1, True, False)
        owner_split._metadata[(129,)](i, gp[0], slots[0, 1 - j], num_warps=2)
    for j in (0, 1):
        local(j)
    outs = [local(j, True) for j in (0, 1)]
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    result = local(rank)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.equal(result.view(torch.int16), outs[rank].view(torch.int16))
    print("IXKN local token partitions checked", rank, x.layer, slab, flush=True)


if __name__ == "__main__":
    p = micro.arguments()
    p.add_argument("--slab", help="width_groups_tail_layout, omit for wide")
    args = p.parse_args()
    with torch.inference_mode():
        run(
            args.rank,
            int(args.chunks),
            tuple(map(int, args.slab.split("_"))) if args.slab else None,
        )
