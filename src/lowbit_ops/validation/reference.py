"""Shared validation imports used by the frozen operator checks."""
import torch
from lowbit_ops.ops.attention.reference import attention_reference
from lowbit_ops.ops.softmax.reference import softmax_reference, log2_softmax_reference


def relative_l2(result: torch.Tensor, reference: torch.Tensor) -> float:
    actual, expected = result.float(), reference.float()
    difference = torch.linalg.vector_norm(actual - expected)
    norm = torch.linalg.vector_norm(expected)
    return (difference / norm.clamp_min(torch.finfo(torch.float32).tiny)).item()
