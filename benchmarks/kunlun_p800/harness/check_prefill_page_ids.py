"""Exercise cache scope and invalid page rejection against actual vLLM contexts."""

from types import SimpleNamespace
import inspect

from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context

import torch

from backends.kunlun_p800 import portable_runtime as rt


def expect(metadata, ids, reused, capacity=4):
    actual, hit = rt._prefill_page_ids(metadata, 256, capacity)
    assert hit is reused and actual.tolist() == ids


def reject(metadata, capacity=4):
    try:
        rt._prefill_page_ids(metadata, 256, capacity)
    except ValueError:
        return
    raise AssertionError("Expected invalid page mapping to be rejected")


def context(mode=CUDAGraphMode.NONE):
    return ForwardContext({}, {}, {}, cudagraph_runtime_mode=mode)


def run():
    rt._PREFILL_REUSE_PAGE_IDS = True
    state = SimpleNamespace(
        block_tables=torch.tensor([[3, 1]], dtype=torch.int32),
        seq_lens_tensor=torch.tensor([256], dtype=torch.int32),
    )
    expect(state, [3, 1], False)
    with override_forward_context(context()):
        expect(state, [3, 1], False)
        expect(state, [3, 1], True)
        reject(state, capacity=3)
        expect(state, [3, 1], True)
        state.block_tables[0, 1] = -1
        reject(state)
        state.block_tables[0, 1] = 2
        expect(state, [3, 2], False)
        state.seq_lens_tensor[0] = 128
        reject(state)
        state.seq_lens_tensor[0] = 256
    with override_forward_context(context()):
        expect(state, [3, 2], False)
    with override_forward_context(context(CUDAGraphMode.FULL)):
        expect(state, [3, 2], False)
        expect(state, [3, 2], False)
    with torch.inference_mode():
        inference_state = SimpleNamespace(
            block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
            seq_lens_tensor=torch.tensor([256], dtype=torch.int32),
        )
        with override_forward_context(context()):
            expect(inference_state, [0, 1], False)
            expect(inference_state, [0, 1], True)
        inference_state.block_tables[0, 0] = 2
        with override_forward_context(context()):
            expect(inference_state, [2, 1], False)
    print("PAGE_IDS_SCOPING_AND_VALIDATION_OK", inspect.getsourcefile(ForwardContext), flush=True)
    return 1
