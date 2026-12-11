"""Generate two-axis FP32 scales with a small floating matrix multiplication."""
import torch
import torch.nn.functional as F


def prep_factor_panels(query_steps, key_steps, depth=32):
    q = (query_steps * 160000.0) * (1.0 / 1024.0)
    k = key_steps * 1024.0
    qhi, khi = q.half(), k.half()
    qlo, klo = (q - qhi.float()).half(), (k - khi.float()).half()
    qterms = torch.stack((qhi,qlo,qhi,qlo),dim=-1)
    kterms = torch.stack((khi,khi,klo,klo),dim=-1)
    return F.pad(qterms,(0,depth-4)), F.pad(kterms,(0,depth-4))


def prep_compact_panels(query_steps, key_steps):
    """Recover the BF16 key peak and divide by 127 in the query factor."""
    key_peak = (key_steps * 127.0).bfloat16().float() * 0.125
    query = query_steps * (160000.0 * 8.0 / 127.0)
    query_high = query.half()
    query_low = (query - query_high.float()).half()
    query_panel = F.pad(torch.stack((query_high, query_low), dim=-1), (0, 2))
    key_panel = F.pad(key_peak.half()[..., None].expand(*key_peak.shape, 2), (0, 2))
    return query_panel, key_panel
