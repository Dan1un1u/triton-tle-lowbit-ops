"""Untimed Top8 intervention. No change in logits, top weights or unchanged IDs."""
import torch


def transplant(live, ref):
    """Replace only non-intersecting memberships, preserving the live slot weights.

    When two or more IDs change, insert the missing reference experts in their
    reference slot order into the affected live slots in live slot order.
    """
    assert live.device.type == ref.device.type == "cpu"
    assert live.shape == ref.shape and live.ndim==2 and live.size(1)==8
    assert live.dtype in (torch.int32,torch.int64) and live.dtype == ref.dtype
    assert min(live.min(),ref.min())>=0 and max(live.max(),ref.max())<128
    assert all(x.sort(1).values.diff(dim=1).ne(0).all() for x in (live,ref))
    same = live[:,:,None]==ref[:,None,:]
    drop = ~same.any(2)
    add = ~same.any(1)
    assert torch.equal(drop.sum(1),add.sum(1))
    ids = live.clone()
    ids[drop] = ref[add]
    assert torch.equal(ids.sort(1).values,ref.sort(1).values)
    assert torch.equal(ids!=live,drop)
    return ids
