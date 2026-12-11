"""Check reusable write-slot validation and the resulting P800 KV bytes."""
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context

from quant_attention import cache
from quant_attention.tensors import QuantizedRows


def context(mode=CUDAGraphMode.NONE):
    return ForwardContext({}, {}, {}, cudagraph_runtime_mode=mode)


def run():
    previous = cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK
    cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK = True
    try:
        slots = torch.arange(256, dtype=torch.int64)
        hits = cache._KUNLUN_COMPLETE_SLOT_HITS
        with override_forward_context(context()):
            assert cache._complete_kunlun_page_slots(slots, 256)
            assert cache._complete_kunlun_page_slots(slots, 256)
            assert cache._KUNLUN_COMPLETE_SLOT_HITS == hits + 1
            assert not cache._complete_kunlun_page_slots(slots, 128)
            slots[127] = 126
            assert not cache._complete_kunlun_page_slots(slots, 256)
            slots[127] = 127
            slots[128:] = slots[:128]
            assert not cache._complete_kunlun_page_slots(slots, 256)
            slots[128:] += 128
            assert cache._complete_kunlun_page_slots(slots, 256)
        with override_forward_context(context(CUDAGraphMode.FULL)):
            hits = cache._KUNLUN_COMPLETE_SLOT_HITS
            assert cache._complete_kunlun_page_slots(slots, 256)
            assert cache._complete_kunlun_page_slots(slots, 256)
            assert cache._KUNLUN_COMPLETE_SLOT_HITS == hits
        with torch.inference_mode():
            infer = torch.arange(256, dtype=torch.int64)
            with override_forward_context(context()):
                assert cache._complete_kunlun_page_slots(infer, 256)
                assert cache._complete_kunlun_page_slots(infer, 256)
            infer[0] = -1
            with override_forward_context(context()):
                assert not cache._complete_kunlun_page_slots(infer, 256)
            device = "cuda"
            generator = torch.Generator().manual_seed(322)
            q = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=device)
            qrows = QuantizedRows(torch.empty_like(q, dtype=torch.int8),
                                  torch.empty(q.shape[:-1], dtype=torch.float32, device=device), 128, 8)
            k, v = (torch.randn((8192, 4, 128), generator=generator, dtype=torch.float32)
                    .bfloat16().to(device) for _ in range(2))
            page_order = torch.arange(63, -1, -1, dtype=torch.int64)
            locations = (page_order[:, None] * 128 + torch.arange(128)).reshape(-1).to(device)
            def matrices():
                return tuple(cache.view_reserved_kv_page(
                    torch.zeros((64, 128, 4, 128), dtype=torch.bfloat16, device=device),
                    8, scale_head_major=True,
                ) for _ in range(2))
            stock, candidate = matrices(), matrices()
            cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK = False
            cache.quantize_qkv_to_paged(q,k,v,locations,*stock,encoded_query=qrows)
            cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK = True
            with override_forward_context(context()):
                # The first call checks the exact buffer the write will use.
                assert cache._complete_kunlun_page_slots(locations, 8192)
                hits = cache._KUNLUN_COMPLETE_SLOT_HITS
                cache.quantize_qkv_to_paged(q,k,v,locations,*candidate,encoded_query=qrows)
                assert cache._KUNLUN_COMPLETE_SLOT_HITS == hits + 1
            for want, found in zip(stock,candidate,strict=True):
                assert torch.equal(want.codes.cpu(), found.codes.cpu())
                assert torch.equal(want.scales.cpu().view(torch.int32),
                                   found.scales.cpu().view(torch.int32))
    finally:
        cache._KUNLUN_REUSE_COMPLETE_SLOT_CHECK = previous
    return dict(status="ok", pages=64, kv_code_elements=2*8192*4*128,
                scale_elements=2*8192*4, checked_mutation=True, checked_new_forward=True,
                checked_graph_scope=True, checked_capacity=True)

