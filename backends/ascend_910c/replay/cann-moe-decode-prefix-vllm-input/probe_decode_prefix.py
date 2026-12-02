"""Verify that a direct prefix list is equivalent to counts for actual runtime operators."""
import json
from pathlib import Path

import torch
import torch_npu
from vllm_ascend.utils import enable_custom_op


@torch.inference_mode()
def run():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    assert enable_custom_op()
    generator = torch.Generator().manual_seed(20261204)
    w = torch.randint(-80, 81, (128,384,2048), generator=generator, dtype=torch.int8).npu()
    w = torch_npu.npu_format_cast(w, 29)
    assert torch_npu.get_npu_format(w)==29
    weight_scale = (torch.rand((128,2048), generator=generator) * 0.01).bfloat16().npu()
    torch.npu.config.allow_internal_format = False
    checks = []
    for ids in ([127,0,4,19,30,63,66,118], [4,15,10,20,0,11,1,2], [127,126,121,120,119,116,100,97]):
        x = torch.randn((1,2048), generator=generator).bfloat16().npu()
        routed_experts = torch.tensor([ids], dtype=torch.int32, device=x.device)
        op = torch.ops._C_ascend.npu_moe_init_routing_custom
        attrs = dict(active_num=8, expert_num=128, expert_tokens_num_flag=True, quant_mode=1,
                     active_expert_range=[0,128])
        counts = op(x, routed_experts, expert_tokens_num_type=1, **attrs)
        prefix = op(x, routed_experts, expert_tokens_num_type=0, **attrs)
        assert all(torch.equal(counts[i], prefix[i]) for i in (0, 1, 3))
        assert torch.equal(prefix[2].cpu(), counts[2].cpu().cumsum(0))
        a = torch.randn((8,384), generator=generator).bfloat16().npu()
        codes, row = torch_npu.npu_dynamic_quant(a)
        def matmul(groups, group_type):
            return torch_npu.npu_grouped_matmul(
                x=[codes], weight=[w], scale=[weight_scale], per_token_scale=[row],
                split_item=2, group_type=0, group_list_type=group_type, group_list=groups,
                output_dtype=torch.bfloat16,
            )[0]
        normal = matmul(counts[2], 1)
        reordered = matmul(prefix[2], 0)
        assert torch.equal(normal, reordered)
        checks.append({"expert_ids": ids, "dispatcher_bitwise_equal": True, "gmm2_bitwise_equal": True})
    result = {"completed": True, "cases": checks, "device": torch.npu.get_device_name(0)}
    Path("/result/prefix-operator-check.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    run()
