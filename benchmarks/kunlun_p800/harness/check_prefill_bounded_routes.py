"""Check complete route metadata for actual and extreme P800 layouts."""
import torch

from backends.kunlun_p800.route_extents_sorted import (
    bounded_routes_from_sorted,
    plan_routes_from_sorted,
)


def compare(sorted_ids, order, tokens, restore, prefix, sizes):
    expected, owners, tails, old_restore, old_prefix = plan_routes_from_sorted(
        sorted_ids, order, panel=512, return_prefix=True)
    live = expected.numel()
    assert live <= tokens.numel()
    assert sizes.cpu().tolist() == [owners.numel(), tails.numel()]
    assert torch.equal(tokens[:live].cpu(), expected.cpu())
    assert not bool(tokens[live:].cpu().count_nonzero())
    assert torch.equal(restore.cpu(), old_restore.cpu())
    assert torch.equal(prefix.cpu(), old_prefix.cpu())
    return live


def check_cases():
    routes = 8192 * 8
    generator = torch.Generator().manual_seed(73)
    order = torch.randperm(routes, dtype=torch.int64, generator=generator).cuda()
    cases = {
        "one_expert": [routes] + [0]*127,
        "even": [routes // 128]*128,
        "maximum_padding": [routes-127] + [1]*127,
        "mixed_short_full": [routes-64-65-127-128, 64,65,127,128] + [0]*123,
        "last_expert": [0]*127+[routes],
    }
    actual = {}
    ids = torch.arange(128, dtype=torch.int32)
    for name, counts in cases.items():
        sorted_ids = ids.repeat_interleave(torch.tensor(counts)).to(device="cuda")
        tokens, restore, prefix, sizes = bounded_routes_from_sorted(sorted_ids,order)
        live = compare(sorted_ids, order, tokens, restore, prefix, sizes)
        assert live == sum(((count+63)//64)*64 for count in counts)
        actual[name] = live
    assert actual["maximum_padding"] == routes + 128 * 63
    return actual

