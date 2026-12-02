"""Encode physical page ids and validity without changing the public page table."""
import torch
import triton
import triton.language as tl


def pack_page_pairs_reference(table):
    assert table.shape == (1, 256) and table.dtype == torch.int32
    pairs = table.view(-1, 2)
    valid = (pairs >= 0) & (pairs < 256)
    safe = torch.where(valid, pairs, 0)
    return (safe[:, 0] | (safe[:, 1] << 8)
            | (valid[:, 0].to(torch.int32) << 16)
            | (valid[:, 1].to(torch.int32) << 17)).contiguous()


@triton.jit
def encode_page_pairs(table, descriptors, PHYSICAL: tl.constexpr):
    pair = tl.arange(0, 128)
    left = tl.load(table + 2 * pair)
    right = tl.load(table + 2 * pair + 1)
    left_valid = (left >= 0) & (left < PHYSICAL)
    right_valid = (right >= 0) & (right < PHYSICAL)
    left = tl.where(left_valid, left, 0)
    right = tl.where(right_valid, right, 0)
    word = left | (right << 8) | (left_valid.to(tl.int32) << 16) | (right_valid.to(tl.int32) << 17)
    tl.store(descriptors + pair, word)


def pack_page_pairs(table):
    assert table.shape == (1, 256) and table.dtype == torch.int32 and table.is_contiguous()
    descriptors = torch.empty((128,), dtype=torch.int32, device=table.device)
    encode_page_pairs[(1,)](table, descriptors, 256, num_warps=1, multibuffer=False)
    return descriptors
