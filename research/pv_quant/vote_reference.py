"""Independent CPU prediction of the number of Cube partial writebacks."""
import hashlib
import json
from pathlib import Path

import torch
from screen import PINS, symmetric


@torch.inference_mode()
def predict(rank):
    path = Path(f"/fixtures/rank{rank}-layer2.pt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PINS[rank]
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ratios = [8, 16, 32, 64]
    split = torch.zeros((4, 2), dtype=torch.int64)
    total = 0
    for h in range(2):
        k, sk = symmetric(data["key"][:, h].float(), 0, bf_scale=True)
        q, sq = symmetric(data["query"][:, h*8:h*8+8].float()*sk, -1)
        # Each tile comprises 64 query positions and 4 pairs of attention heads.
        for start in range(0, 8192, 64):
            end = 24576 + start + 64
            bands = (end+255)//256
            code = q[start:start+64].reshape(-1, 128)
            logits = code @ k[:bands*256].T
            mask = torch.arange(bands*256)[None, :] > 24576+start+torch.arange(64).repeat_interleave(8)[:, None]
            logits.masked_fill_(mask, -torch.inf)
            # Rounding, positive rescaling and exponentiation preserve order.
            peak = logits.view(64, 4, 2, bands, 2, 128).amax(-1)
            visible = peak.isfinite()
            step = (sq[start:start+64]*(1024/(128**.5))).reshape(64,4,2,1,1)
            y = ((peak/1024).round().clamp(-128,127).half()*step.half()).float().exp()
            y.masked_fill_(~visible,0.)
            hi,lo = y.amax(-1),y.amin(-1)
            for i,r in enumerate(ratios):
                vote = (hi > r*lo).permute(1,0,2,3).reshape(4,4,32,bands).any(2)
                split[i,0] += vote.any(1).sum()
                split[i,1] += vote.sum()
            total += 4*bands
    assert total == 115200
    return dict(rank=rank,total=total,by_ratio={r:dict(split=int(s),groups=int(g),
                predicted_L0C_to_GM_KB=11042816+int(s)*32) for r,(s,g) in zip(ratios,split)})


if __name__ == "__main__":
    torch.set_num_threads(4)
    for rank in (0,1):
        print(json.dumps(predict(rank)),flush=True)
