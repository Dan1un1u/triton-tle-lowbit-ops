"""Direct projected BF16 V control shared by the layer replay and the model."""

import triton
import triton.language as tl


@triton.jit
def pack_raw_bf16(values, dst):
    # Same page order as C8's expanded V. Read the current layer's BF16
    # projection directly. Retain original INT8 pages for guard and decode.
    pid = tl.program_id(0)
    page = pid // 8
    head = (pid // 4) % 2
    group = pid % 4
    rows = tl.arange(0, 128)
    lane = tl.arange(0, 32)
    tile = (page * 128 + rows) * 256 + head * 128 + group * 32
    raw = tl.load(values + tile[:, None] + lane[None, :])
    halves = tl.arange(0, 2)
    cols = tl.arange(0, 16)
    offset = (
        pid * 4096
        + halves[None, :, None] * 2048
        + rows[:, None, None] * 16
        + cols[None, None, :]
    )
    tl.store(dst + offset, tl.reshape(raw, (128, 2, 16)))
