"""Check that two 910C devices can communicate inside the benchmark container."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu  # Registers the NPU device and the HCCL backend.


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=60))
    try:
        device = torch.device(f"npu:{rank}")
        value = torch.full((32, 32), rank + 1, device=device, dtype=torch.float16)
        dist.all_reduce(value)
        host_value = value.cpu()
        torch.testing.assert_close(host_value, torch.full_like(host_value, 3))
        result = value @ value
        assert result[0, 0].item() == 288
        print(f"ASCEND_TP2_OK rank={rank} device={torch.npu.get_device_name(rank)}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
