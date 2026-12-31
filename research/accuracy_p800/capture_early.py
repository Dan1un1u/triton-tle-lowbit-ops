"""Dump actual early-bank operands to a private, throwaway copy for a CPU check."""
from pathlib import Path
import torch

import attention_boundary as boundary


def save(ctx):
    groups, audit, held, _, _, meta = boundary.prepare(ctx, 0)
    repaired = meta["repairs"]
    op = groups["custom"]
    op.with_host()
    audit()
    work = op.known["launch"]
    q,k,v,qs,ks = op.known["keep"]
    center,inverse = work.shift_reference
    if center.numel() == q.numel() // (64*128):
        center = center.repeat_interleave(64)
    n = 8192*32
    assert center.numel() == inverse.numel() == work.mass_buffer.numel() == n
    assert list(held[-1].shape) == [8192,32,128]
    assert sum(len(group) for _,group in op.plan)==repaired
    state = dict(q=q, k=k, v=v, qs=qs, ks=ks, output=held[-1], inverse=inverse,
                 center=center, factors=work.compact_factor, mass=work.mass_buffer,
                 upper=work.upper, guard=op.guard)
    result = {key: t.detach().cpu().contiguous().clone() for key,t in state.items()}
    result.update(repair_plan=op.plan, key_tile=boundary.full.key_tile(ctx), layer=0)
    with Path(f"first-{ctx}.pt").open("xb") as f:
        torch.save(result,f)
    print("EARLY_DUMP",ctx,repaired,flush=True)


if __name__ == "__main__":
    assert __debug__
    worker = boundary.configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for context in boundary.SHORT:
            save(context)
