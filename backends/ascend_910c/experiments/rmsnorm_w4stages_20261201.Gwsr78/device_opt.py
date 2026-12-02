"""Run the same fixed-point epilogue with different 910C projection layouts."""

from dataclasses import replace

import numpy as np
import triton

from kernels import (
    DeviceProjection,
    _cube,
    _cube_w4,
    _pack_and_reduce,
    _project_to_u8,
    projection_tiles,
    w4_projection_tiles,
)


INLINE_WORD_BITS = {"w4_u8": 8, "w4_u32": 32}
STAGED_WORD_BITS = {"w4_stage_u8": 8, "w4_stage_u32": 32}
PACKED_WORD_BITS = {**INLINE_WORD_BITS, **STAGED_WORD_BITS}
VARIANTS = ("w4_original", "w4_resident", *PACKED_WORD_BITS, "w8")


def _expand_w4(weights, expected):
    """Expand low/high signed nibbles in [K, N/2] to [N, K] once at load."""
    encoded = weights.astype(np.int8)
    expanded = np.empty(expected.T.shape, dtype=np.int8)
    expanded[:, 0::2] = ((encoded & 15) ^ 8) - 8
    expanded[:, 1::2] = encoded >> 4
    if not np.array_equal(expanded.T, expected):
        raise ValueError("Resident INT8 weights must reproduce the original W4 codes")
    return expanded.T


class ProjectionVariant(DeviceProjection):
    """Substitute projection storage and launch while keeping RMSNorm unchanged."""

    def __init__(self, case, variant, device="npu:0", cube_tile=None, m_group=1, epilogue_block=None,
                 word_vector=False, pack_tile=None):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown weight layout {variant!r}")
        if case.weight_bits != (8 if variant == "w8" else 4):
            raise ValueError(f"{variant} received {case.weight_bits}-bit weights")
        if not isinstance(m_group, int) or m_group < 1 or (variant not in INLINE_WORD_BITS and m_group != 1):
            raise ValueError("Only inline tile-packed variants support multiple row tiles per program")

        rows = case.fixture.residual.shape[0]
        columns, width = case.weight_i8.shape
        self.staged = variant in STAGED_WORD_BITS
        default_tile = (
            projection_tiles(rows, columns)
            if self.staged or variant in {"w4_resident", "w8"}
            else w4_projection_tiles(rows)
        )
        tile = tuple(cube_tile) if cube_tile is not None else default_tile
        _, bn, bk = tile
        if min(tile) < 1 or width % bk or columns % bn:
            raise ValueError(f"Incompatible projection tile {tile} for N={columns}, K={width}")
        self.pack_tile = None
        if pack_tile is not None and not self.staged:
            raise ValueError("Only staged variants accept a separate packed layout tile")

        storage = case
        self.word_bits = PACKED_WORD_BITS.get(variant)
        if variant == "w4_resident":
            # Use the established W8 upload and kernel on unmodified W4 codes.
            storage = replace(case, weight_bits=8, weight_i8=_expand_w4(case.weight_packed, case.weight_i8))
        elif self.word_bits is not None:
            from packed_opt import pack_tiled_weights

            self.pack_tile = tile
            if self.staged:
                from packed_opt import launch_unpack_tiled_w4

                self._launch_decoder = launch_unpack_tiled_w4
                self.pack_tile = tuple(pack_tile) if pack_tile is not None else w4_projection_tiles(rows)
            else:
                from packed_opt import launch_tiled_w4

                self._launch_tiled = launch_tiled_w4
            packed = pack_tiled_weights(case.weight_i8, self.pack_tile, self.word_bits)
            if self.word_bits == 32:
                # TorchNPU transports the same 32 bits in a supported INT32 tensor.
                packed = packed.view(np.int32)
            storage = replace(case, weight_packed=packed)

        super().__init__(storage, device, cube_tile=tile, epilogue_block=epilogue_block, integer_only=True)
        self.variant = variant
        self.weight_bits = case.weight_bits
        self.m_group = m_group
        self.word_vector = word_vector
        self.decoded_scratch = None
        if self.staged:
            self.decoded_scratch = self.buffers["irq"]["signed_input"].new_empty((width, columns))

    def _launch_input(self, buffers, rows):
        return _pack_and_reduce[(rows,)](
            buffers["x"], buffers["signed_input"], buffers["square_sum"], buffers["rho_q16"], self.lut,
            self.sx, self.zx, self.eps, self.eps_q8, True, enable_fp_fusion=False,
        )

    def _launch_dot(self, buffers, rows):
        bm, bn, bk = self.cube_tile
        n = self.columns
        signed_input, raw_dot = buffers["signed_input"], buffers["raw_dot"]
        if self.variant in INLINE_WORD_BITS:
            return self._launch_tiled(
                signed_input, self.weight_packed, raw_dot, rows, n, self.cube_tile, self.word_bits, self.m_group,
                word_vector=self.word_vector,
            )
        grid = (triton.cdiv(rows, bm), triton.cdiv(n, bn))
        if self.variant == "w4_original":
            return _cube_w4[grid](
                signed_input, self.weight_packed, raw_dot, rows, n, bm, bn, bk,
                multibuffer=False, enable_fp_fusion=False,
            )
        if self.staged:
            self.call_unpack()
            weight = self.decoded_scratch
        else:
            weight = self.weight_i8
        return _cube[grid](signed_input, weight, raw_dot, rows, n, bm, bn, bk, enable_fp_fusion=False)

    def _call(self, scheme, buffers, rows):
        if scheme != "irq":
            raise ValueError("Projection variants run the fixed-point IRQ path")
        self._launch_input(buffers, rows)
        compiled = self._launch_dot(buffers, rows)
        n = self.columns
        block = self.epilogue_block or (512 if rows == 1 else 2048)
        _project_to_u8[(rows, triton.cdiv(n, block))](
            buffers["raw_dot"], self.correction, buffers["rho_q16"], self.multipliers,
            buffers["u8"], self.sy, self.zy, n, block, True, self.split32, enable_fp_fusion=False,
        )
        return compiled

    def call(self, scheme="irq"):
        return self._call(scheme, self.buffers[scheme], self.rows)

    def call_input(self):
        """Prepare A8 input for isolated steady-state projection measurements."""
        return self._launch_input(self.buffers["irq"], self.rows)

    def call_dot(self):
        """Write INT32 projection, including unpack when the weights are staged."""
        return self._launch_dot(self.buffers["irq"], self.rows)

    def call_unpack(self):
        """Decode the staged weights to temporary dense storage."""
        if not self.staged:
            raise ValueError("An independent decoder exists only for staged weights")
        return self._launch_decoder(
            self.weight_packed, self.decoded_scratch, self.columns, self.pack_tile, self.word_bits,
            word_vector=self.word_vector,
        )

    def weight_metadata(self):
        unpacked = self.variant in {"w4_resident", "w8"}
        tensor = self.weight_i8 if unpacked else self.weight_packed
        payload_bytes = tensor.numel() * tensor.element_size()
        qparam_bytes = sum(t.numel() * t.element_size() for t in (self.scales, self.correction, self.multipliers))
        scratch_bytes = 0
        if self.staged:
            scratch_bytes = self.decoded_scratch.numel() * self.decoded_scratch.element_size()
        word_bits = 8 if unpacked or self.variant == "w4_original" else self.word_bits
        return {
            "logical_weight_bits": self.weight_bits,
            "weight_payload_bytes": payload_bytes,
            "weight_qparam_bytes": qparam_bytes,
            "persistent_weight_bytes": payload_bytes + qparam_bytes,
            "projection_scratch_bytes": scratch_bytes,
            "weight_tensor_shape": list(tensor.shape),
            "weight_tensor_dtype": str(tensor.dtype).removeprefix("torch."),
            "packed_word_bits": None if unpacked else word_bits,
            "word_decode": ("flat_byte_split" if self.word_vector else "static_shifts") if self.word_bits == 32 else None,
            "cube_tile": list(self.cube_tile),
            "packed_tile": list(self.pack_tile) if self.pack_tile is not None else None,
            "m_group": self.m_group,
        }
