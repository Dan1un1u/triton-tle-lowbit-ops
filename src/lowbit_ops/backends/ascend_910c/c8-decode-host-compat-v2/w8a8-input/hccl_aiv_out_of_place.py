"""Run a two-rank AIV sum on the producer stream with distinct output storage."""

import ctypes as ct

import torch
import torch.distributed as dist


class DirectAivSum:
    def __init__(self, rank, path="/result/hccl_aiv_out_of_place.so"):
        assert dist.get_world_size() == 2 and dist.get_rank() == rank
        lib = ct.CDLL(path)
        self.lib = lib
        self.handle = ct.c_void_p()
        lib.flagos_hccl_root_info_size.argtypes = []
        lib.flagos_hccl_root_info_size.restype = ct.c_size_t
        for key, args in (
            ("root_info", [ct.c_void_p]),
            ("aiv_init", [ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_void_p)]),
            ("sum_bf16", [ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_void_p]),
            ("destroy", [ct.c_void_p]),
        ):
            callback = getattr(lib, "flagos_hccl_" + key)
            callback.argtypes, callback.restype = args, ct.c_int
        size = lib.flagos_hccl_root_info_size()
        root = ct.create_string_buffer(size)
        if rank == 0:
            self.check(lib.flagos_hccl_root_info(root), "get root info")
        # Broadcast opaque bootstrap data on the existing group. Use int32 so
        # this also works on HCCL releases with a limited byte dtype list.
        packet = torch.tensor(list(root.raw), dtype=torch.int32, device=f"npu:{rank}")
        dist.broadcast(packet, src=0)
        root = ct.create_string_buffer(bytes(packet.cpu().tolist()), size)
        self.check(lib.flagos_hccl_aiv_init(root, rank, ct.byref(self.handle)), "init AIV group")
        assert self.handle.value

    @staticmethod
    def check(rc, label):
        if rc:
            raise RuntimeError(f"HCCL {label} error {rc}")

    def __call__(self, partial):
        assert partial.is_contiguous() and partial.device.type == "npu" and partial.dtype == torch.bfloat16
        result = torch.empty_like(partial)
        stream = torch.npu.current_stream(partial.device).npu_stream
        self.check(self.lib.flagos_hccl_sum_bf16(
            partial.data_ptr(), result.data_ptr(), partial.numel(), self.handle, stream), "all-reduce")
        return result

    def close(self):
        if self.handle.value:
            self.check(self.lib.flagos_hccl_destroy(self.handle), "destroy AIV group")
            self.handle = ct.c_void_p()
