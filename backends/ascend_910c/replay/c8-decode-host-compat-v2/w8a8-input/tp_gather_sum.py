"""Compare the deployed AllGather sum with a dedicated AIV group for one BF16 row."""
from datetime import timedelta
from os import environ

import torch
import torch.distributed as dist


GATHER_SUM = environ.get("FLAGOS_TP_GATHER_SUM") == "1"
AIV_DECODE_REDUCE = environ.get("FLAGOS_TP_AIV_DECODE_REDUCE") == "1"
WIDTH = 2048


class GatherSum:
    def __init__(self, rank):
        from vllm.distributed import get_tp_group
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        tp = get_tp_group()
        assert tp.world_size == 2 and tp.device_communicator.device_group is tp.device_group
        assert dist.get_backend(tp.device_group) == "hccl"
        self.rank = rank
        self.tp_group = tp.device_group
        self.aiv_group = self.new_aiv_group(tp.ranks) if AIV_DECODE_REDUCE else None
        self.captured_calls = 0
        self.snapshots = []
        self.capture_mode = None
        self.direct = None
        self.calls = dict(native=0, direct=0, down=0)
        self.captured = dict(native=[], direct=[], down=[])
        baseline = tp._all_reduce_out_place

        def reduce(partial):
            if (partial.shape != (1, WIDTH) or partial.dtype != torch.bfloat16
                    or partial.device.type != "npu" or not partial.is_contiguous()):
                return baseline(partial)
            capturing = getattr(_EXTRA_CTX, "capturing", False)
            if capturing and self.capture_mode in ("direct", "down"):
                witness = partial
                result = self.direct(partial)
            elif self.aiv_group is None:
                witness = self.gather(partial)
                result = witness[:1] + witness[1:]
            else:
                witness = partial
                result = partial.clone()
                dist.all_reduce(result, group=self.aiv_group)
            if capturing and self.capture_mode is not None:
                self.calls[self.capture_mode] += 1
                samples = self.captured[self.capture_mode]
                if len(samples) < 3:
                    samples.append((witness, result))
            if capturing:
                self.captured_calls += 1
                if len(self.snapshots) < 3:
                    self.snapshots.append((witness, result))
            return result

        tp._all_reduce_out_place = reduce

    @staticmethod
    def new_aiv_group(ranks):
        import torch_npu

        assert sorted(ranks) == [0, 1] and dist.get_world_size() == 2
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_op_expansion_mode": 3}
        group = dist.new_group(ranks=ranks, timeout=timedelta(seconds=120),
                               backend="hccl", pg_options=options)
        warm_up = torch.ones(1, dtype=torch.bfloat16, device="npu")
        dist.all_reduce(warm_up, group=group)
        assert warm_up.item() == 2
        return group

    def gather(self, partial):
        gathered = torch.empty((2, WIDTH), dtype=partial.dtype, device=partial.device)
        dist.all_gather_into_tensor(gathered, partial, group=self.tp_group)
        return gathered

    def verify(self):
        assert self.captured_calls >= 96 and len(self.snapshots) == 3, self.captured_calls
        proofs = []
        for inputs, total in self.snapshots:
            if self.aiv_group is not None:
                inputs = self.gather(inputs)
            gathered = inputs.cpu().float()
            expected = (gathered[:1] + gathered[1:]).bfloat16()
            output = total.cpu()
            error = ((output.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).item()
            assert torch.isfinite(output).all().item() and output.equal(expected), (self.rank, error)
            proofs.append(dict(relative_l2=error, elements=output.numel()))
        return dict(rank=self.rank, captured_calls=self.captured_calls, checks=proofs,
                    method="aiv_group_all_reduce" if AIV_DECODE_REDUCE else "all_gather_sum")

    def reference(self, mode):
        assert self.calls[mode] == 97 and len(self.captured[mode]) == 3
        torch.npu.synchronize()
        errors = []
        for value, total in self.captured[mode]:
            partials = self.gather(value).cpu().float()
            expected = (partials[:1] + partials[1:]).bfloat16()
            output = total.cpu()
            error = ((output.float() - expected.float()).norm()
                     / expected.float().norm().clamp_min(1e-12)).item()
            assert torch.isfinite(output).all().item() and output.equal(expected), (self.rank, mode, error)
            errors.append(error)
        return dict(rank=self.rank, mode=mode, relative_l2=errors)
