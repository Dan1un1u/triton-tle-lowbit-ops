"""Route fixed-request vLLM projections through the verified 910C writeback."""

import ctypes
from hashlib import sha256
import importlib
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUUtils
from vllm.forward_context import get_forward_context

from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, HEADS, KV_HEADS, QUERY, cache


KERNEL_PIN = "fc7ebde6ffcad4327dc6083d7e75ea266858eccdf17cf621515ee36685644047"
SOURCE_PIN = "ca226aac8c5559904646765e3f358dcdd394c8d8af58f5102338676844312ae1"
CHECK_LAYERS = frozenset({0, 2, 47})
PTR = ctypes.c_void_p
I32 = ctypes.c_int32


class NativeArguments(ctypes.Structure):
    _fields_ = [(n, PTR) for n in (
        "ffts", "lock", "workspace", "projection", "q", "k", "v", "q_weight", "k_weight",
    )] + [("rows", I32), ("positions", PTR), ("rotary", PTR)] + [(n, PTR) for n in (
        "q_prefix", "k_prefix", "q_codes", "q_scale", "q_fast", "k_scale", "slots", "cache_k",
    )] + [(n, I32) for n in ("prefix", "capacity", "grid_x", "grid_y", "grid_z")]


@triton.jit
def remap_c8_slots(positions, native_slots, block_table, output,
                   TOKENS: tl.constexpr, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    pos = tl.load(positions + i, i < TOKENS, other=-1).to(tl.int64)
    native = tl.load(native_slots + i, i < TOKENS, other=-1)
    valid = (native >= 0) & (pos >= 0) & (pos < TOKENS)
    page = tl.load(block_table + pos // PAGE_SIZE, valid, other=-1).to(tl.int64)
    tl.store(output + i, tl.where(valid & (page >= 0), page * PAGE_SIZE + pos % PAGE_SIZE, -1), i < TOKENS)


class LiveFusedRope:
    def __init__(self, overlay):
        self.overlay = overlay
        self.vendor = importlib.import_module("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope")
        assert sha256(Path(self.vendor.__file__).read_bytes()).hexdigest() == SOURCE_PIN
        self.original = self.vendor.split_qkv_rmsnorm_rope_kernel
        self.vendor.split_qkv_rmsnorm_rope_kernel = self
        self.runtime = ctypes.CDLL("libruntime.so")
        self.runtime.rtKernelLaunch.argtypes = [PTR, ctypes.c_uint32, PTR, ctypes.c_uint32, PTR, PTR]
        self.runtime.rtKernelLaunch.restype = ctypes.c_int
        self.runtime.rtGetC2cCtrlAddr.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)]
        self.runtime.rtGetC2cCtrlAddr.restype = ctypes.c_int
        ffts, length = ctypes.c_uint64(), ctypes.c_uint32()
        assert self.runtime.rtGetC2cCtrlAddr(ctypes.byref(ffts), ctypes.byref(length)) == 0
        assert ffts.value and length.value
        self.ffts = ffts.value
        binary = Path("/relinked-rope/rope-qk.o").read_bytes()
        assert sha256(binary).hexdigest() == KERNEL_PIN
        self.handle = NPUUtils().load_binary("flagos_norm_rope_qk_native", binary, 0, torch.npu.current_device(), "aiv")
        assert self.handle[0] and self.handle[1]
        device = overlay.states[0].packed[0].device
        self.codes = torch.empty((CONTEXT, HEADS, DIM), device=device, dtype=torch.int8)
        self.scales = torch.empty((CONTEXT, HEADS), device=device, dtype=torch.float32)
        self.fast = torch.empty_like(self.scales)
        self.slots = torch.empty(CONTEXT, device=device, dtype=torch.int64)
        self.pending = None
        self.reset(False, False)

    def reset(self, active, verify):
        assert self.pending is None
        assert not getattr(self, "active", False) or self.next_layer == len(self.overlay.states)
        self.active, self.verify = active, verify
        self.next_layer = self.launches = self.slot_launches = 0
        self.slot_key = None
        self.checks = []

    def __getitem__(self, grid):
        original = self.original[grid]

        def launch(*args, **kwargs):
            if not self.active or tuple(args[0].shape) != (CONTEXT, (HEADS + 2 * KV_HEADS) * DIM):
                return original(*args, **kwargs)
            assert self.pending is None and self.next_layer in self.overlay.states
            state = self.overlay.states[self.next_layer]
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, list):
                (metadata,) = metadata
            if isinstance(metadata, dict):
                metadata = metadata[state.layer.layer_name]
            assert metadata.num_prefills == 1 and metadata.num_decodes == 0
            assert metadata.num_actual_tokens == metadata.max_query_len == CONTEXT
            assert tuple(metadata.seq_lens_list) == (CONTEXT,) and metadata.causal
            assert metadata.kvcomp_metadata is None and state.calibrated and state.page_size == C8_PAGE
            assert tuple(grid) == (48, 1, 1) and args[5] is None and args[7] is None
            data, q, k, v, qw, kw = (args[i] for i in (0, 1, 2, 3, 4, 6))
            positions, rotary = args[-2:]
            assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (data, q, k, v, qw, kw, rotary))
            assert positions.dtype == torch.int64 and positions.is_contiguous() and positions.numel() == CONTEXT
            assert metadata.slot_mapping.is_contiguous() and metadata.slot_mapping.numel() >= CONTEXT
            assert qw.numel() == kw.numel() == DIM and rotary.shape[-1] == DIM
            assert q.shape == (CONTEXT, HEADS * DIM) and k.shape == v.shape == (CONTEXT, KV_HEADS * DIM)
            assert state.scales[0].dtype == torch.bfloat16 and state.scales[0].is_contiguous()
            key = positions.data_ptr(), metadata.slot_mapping.data_ptr(), state.logical_table.data_ptr()
            if key != self.slot_key:
                remap_c8_slots[(triton.cdiv(CONTEXT, 256),)](
                    positions, metadata.slot_mapping, state.logical_table, self.slots, CONTEXT, C8_PAGE, 256,
                    num_warps=4, multibuffer=False,
                )
                self.slot_key = key
                self.slot_launches += 1
            shadow = None
            if self.verify and self.next_layer in CHECK_LAYERS:
                shadow = tuple(torch.empty_like(x) for x in (q, k, v))
                original(data, *shadow, *args[4:], **kwargs)
                q[QUERY:].zero_()
                k[QUERY:].zero_()
                self.codes[:QUERY].fill_(-128)
                self.scales[:QUERY].fill_(-1)
                self.fast[:QUERY].fill_(-1)
                assert torch.equal(positions.flatten(), torch.arange(CONTEXT, device=positions.device))
                assert (metadata.slot_mapping[:CONTEXT] >= 0).all().item()
                assert torch.equal(self.slots, positions.flatten())
            pointers = tuple(t.data_ptr() for t in (data, q, k, v, qw, kw))
            destinations = tuple(t.data_ptr() for t in (
                q, k, self.codes, self.scales, self.fast, state.scales[0], self.slots, state.packed[0],
            ))
            launch_args = NativeArguments(
                self.ffts, None, None, *pointers, CONTEXT, positions.data_ptr(), rotary.data_ptr(),
                *destinations, QUERY, state.packed[0].shape[0] * C8_PAGE, 48, 1, 1,
            )
            status = self.runtime.rtKernelLaunch(self.handle[1], 48, ctypes.byref(launch_args),
                                                 ctypes.sizeof(launch_args), None, torch.npu.current_stream().npu_stream)
            assert status == 0, status
            self.launches += 1
            self.pending = state, (q.data_ptr(), k.data_ptr(), v.data_ptr()), shadow

        return launch

    def consume(self, state, q, k, v):
        assert self.active and self.pending is not None
        owner, pointers, shadow = self.pending
        assert owner is state and pointers == (q.data_ptr(), k.data_ptr(), v.data_ptr()), state.layer.layer_name
        self.pending = None
        self.next_layer += 1
        return shadow

    def prepared(self, context):
        begin = context - QUERY
        q = cache.QuantizedRows(self.codes[begin:context], self.scales[begin:context], DIM, 8)
        return q, self.fast[begin:context]

    def check_writeback(self, state, q, k, v, shadow):
        ref_q, ref_k, ref_v = (tensor.view_as(actual) for tensor, actual in zip(shadow, (q, k, v), strict=True))
        assert ref_q[:QUERY].equal(q[:QUERY]) and ref_k[:QUERY].equal(k[:QUERY])
        assert v.equal(ref_v) and (q[QUERY:] == 0).all().item() and (k[QUERY:] == 0).all().item()
        assert (self.codes[:QUERY] == -128).all().item()
        assert (self.scales[:QUERY] == -1).all().item() and (self.fast[:QUERY] == -1).all().item()
        assert self.fast[QUERY:].equal(self.scales[QUERY:] * 8)
        pages = CONTEXT // C8_PAGE
        results = []
        for source, scale, packed in zip((ref_k, ref_v), state.scales, state.packed, strict=True):
            want = (source.float() / scale.float()[None, :, :]).round().clamp(-127, 127).to(torch.int8)
            actual = packed[:pages].permute(0, 3, 1, 2, 4).contiguous().view_as(want)
            difference = (actual.float() - want.float()) * scale.float()
            error = float(difference.norm() / (want.float() * scale.float()).norm().clamp_min(1e-12))
            assert error < .01
            results.append(dict(relative_l2=error, exact=actual.equal(want)))
        self.checks.append(dict(layer=state.layer.layer_name, tokens=CONTEXT, bf16_prefix=QUERY,
                                untouched_bf16_suffix=True, key=results[0], value=results[1]))

    def status(self):
        assert self.pending is None
        return dict(enabled=self.active, launches=self.launches, slot_launches=self.slot_launches,
                    consumed_layers=self.next_layer, checks=self.checks, binary_sha256=KERNEL_PIN)
