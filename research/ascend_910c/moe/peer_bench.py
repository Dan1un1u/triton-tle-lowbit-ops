"""Isolate transport. Copy-only timings do not contain the final reduction."""
import torch
from statistics import median

from moe_peer import Peer, M, copy


def probe(rank, size, reps, inner, measure):
    device = f"npu:{rank}"
    assert 1 <= size <= 128
    p = Peer(size*M)
    try:
        x = torch.arange(0, size*M//4, dtype=torch.int32).remainder_(2**20).to(device)
        y = torch.empty_like(x)
        peer_ref = x + (1-rank)*(1<<21)
        x += rank * (1<<21)
        for j in range(16):
            # A constant payload could conceal a lost notification.
            sent = x + j
            copy(y, p.transmit(sent), p.nbytes)
            ref = peer_ref+j
            if not torch.equal(y,ref):
                # Only synthetic data. Diagnose the first incomplete transfer.
                delta = (y.cpu()!=ref.cpu()).nonzero().flatten()
                i = int(delta[0])
                print("PEER_SYNTHETIC",rank,size,j,len(delta),i,int(delta[-1]),int(y[i]),int(ref[i]),flush=True)
                raise ValueError("incomplete peer exchange")
        p.sync()
        print("MOE_PEER_VALID",rank,size,flush=True)
        rows = measure({"exchange":lambda m:p.transmit(x),
                        "notify":lambda m:p.publish()},reps,inner)
        copy(y, p.transmit(x), p.nbytes)
        assert torch.equal(y,peer_ref)
        summary = {k:median(r["ms"]/r["inner"] for r in rows if r["name"]==k)
                   for k in ("exchange","notify")}
        print("MOE_PEER_MS",rank,size,summary,flush=True)
        return dict(layer=size, bytes=p.nbytes, samples=rows,summarized=summary,bitwise=True)
    finally:
        p.close()
