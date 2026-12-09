"""S5000 native TME/SQMMA path for routed W8A8 Prefill experts."""

import ctypes
from functools import cache
import os
from .native import library_path

import torch


use_packed_down = True
use_packed_gate = True
down_dispatches = [0, 0]


def enabled():
    return os.environ.get("FLAGOS_S5000_NATIVE_EXPERT_PREFILL") == "1"


def packing_enabled():
    return enabled() and os.environ.get("FLAGOS_S5000_DOWN_COLUMN_PACK") == "1"


@cache
def _packed_column_order(device, columns):
    column = torch.arange(columns, device=device, dtype=torch.int64)
    return (column & ~31) | ((column & 7) << 2) | ((column >> 3) & 3)


def pack_down_weights(weight, scales):
    """Match native per-lane stores to the logical output column order."""
    if (tuple(weight.shape) != (128, 2048, 768) or weight.device.type != "musa"
            or weight.dtype != torch.int8 or tuple(scales.shape[:2]) != (128, 2048)):
        return None
    order = _packed_column_order(weight.device, weight.size(1))
    return weight.index_select(1, order).contiguous(), scales.index_select(1, order).contiguous()


def gate_packing_enabled():
    return enabled() and os.environ.get("FLAGOS_S5000_GATE_COLUMN_PACK") == "1"


def pack_gate_weights(weight, scales):
    if (tuple(weight.shape) != (128, 1536, 2048) or weight.device.type != "musa"
            or weight.dtype != torch.int8 or tuple(scales.shape[:2]) != (128, 1536)):
        return None
    order = _packed_column_order(weight.device, weight.size(1))
    return weight.index_select(1, order).contiguous(), scales.index_select(1, order).contiguous()


_GATE_PARAMETERS = ("w13_weight", "w13_weight_scale")


@cache
def logical_gate_columns(device, columns):
    column = torch.arange(columns, device=device, dtype=torch.int64)
    return (column & ~31) | ((column & 3) << 3) | ((column >> 2) & 7)


def _canonical_gate_state(layer, state, prefix, local_metadata):
    for name in _GATE_PARAMETERS:
        key = prefix + name
        value = state.get(key)
        if value is not None:
            state[key] = value.index_select(1, logical_gate_columns(value.device, value.size(1)))


def _pack_gate_state(layer, state, prefix, local_metadata, strict, missing, unexpected, errors):
    for name in _GATE_PARAMETERS:
        key = prefix + name
        value = state.get(key)
        if value is not None and value.shape == getattr(layer, name).shape:
            state[key] = value.index_select(1, _packed_column_order(value.device, value.size(1)))


def _refresh_gate_sums(layer, incompatible_keys):
    sums = getattr(layer, "_flagos_decode_gate_sums", None)
    if sums is not None:
        from lowbit_ops.backends.mthreads_s5000.decode_dot4 import prepare_weight_sums
        with torch.no_grad():
            sums.copy_(prepare_weight_sums(layer.w13_weight))


def configure_gate_weights(layer):
    if not gate_packing_enabled() or getattr(layer, "_flagos_gate_shared", False):
        return
    packed = pack_gate_weights(layer.w13_weight, layer.w13_weight_scale)
    if packed is None:
        return
    weight, scale = packed
    if os.environ.get("FLAGOS_S5000_GATE_SHARED_LAYOUT") == "1":
        with torch.no_grad():
            layer.w13_weight.copy_(weight)
            layer.w13_weight_scale.copy_(scale)
        layer._flagos_gate_shared = True
        layer.register_state_dict_post_hook(_canonical_gate_state)
        layer.register_load_state_dict_pre_hook(_pack_gate_state)
        layer.register_load_state_dict_post_hook(_refresh_gate_sums)
    else:
        layer.register_buffer("_flagos_packed_gate_weight", weight, persistent=False)
        layer.register_buffer("_flagos_packed_gate_scale", scale, persistent=False)


@cache
def _projection(down, packed_down=False, packed_gate=False):
    if packed_gate:
        name = "native_prefill_gate_column_packed.so"
    elif packed_down:
        name = "native_prefill_down_column_packed.so"
    elif down:
        name = "native_prefill_down_staged_scales.so"
    else:
        name = "native_prefill_experts_lib.so"
    library = ctypes.CDLL(str(library_path(name)))
    launch = library.flagos_grouped_projection
    launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


@cache
def _multiprocessors(device):
    return torch.musa.get_device_properties(device).multi_processor_count


def project(activation, weight, act_scales, weight_scales, plan, *,
            down=False, packed_down=False, packed_gate=False):
    rows, inner = activation.shape
    experts, columns, _ = weight.shape
    result = torch.empty((rows, columns), device=activation.device, dtype=torch.bfloat16)
    a_scales = act_scales.float().contiguous()
    w_scales = weight_scales.float().contiguous()
    stream = torch.musa.current_stream(activation.device)
    handle = getattr(stream, "musa_stream", None)
    if handle is None:
        handle = stream.cuda_stream
    tensors = (activation, weight, a_scales, w_scales, result, *plan)
    if down:
        down_dispatches[int(packed_down)] += 1
    status = _projection(down, packed_down, packed_gate)(
        *(tensor.data_ptr() for tensor in tensors), rows, columns, inner, experts,
        _multiprocessors(activation.device.index), handle,
    )
    if status:
        raise RuntimeError(f"S5000 native grouped projection failed to launch (MUSA status {status})")
    return result
