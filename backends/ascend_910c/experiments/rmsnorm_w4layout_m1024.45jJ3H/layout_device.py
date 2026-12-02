"""Time packed W4 decode, Cube, and their full fixed-point projection on 910C."""

import triton

from device_opt import ProjectionVariant
from kernels import _cube


CUBE_TILE = (64, 128, 256)
DEFAULT_UNPACK_TILE = (64, 64, 128)
ROWMAJOR_VARIANTS = ("w4_stage_u8", "w4_stage_u32")
TILED_VARIANTS = {"w4_tile_u8": "w4_stage_u8"}
VARIANTS = ("w4_resident", *ROWMAJOR_VARIANTS, *TILED_VARIANTS)


class LayoutProjection(ProjectionVariant):
    """Keep the original IRQ arithmetic and split staging from the Cube launch."""

    def __init__(self, case, variant, device="npu:0", unpack_tile=DEFAULT_UNPACK_TILE,
                 word_vector=False):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown projection layout {variant!r}")
        self.tiled_scratch = variant in TILED_VARIANTS
        base_variant = TILED_VARIANTS.get(variant, variant)
        pack_tile = tuple(unpack_tile) if base_variant in ROWMAJOR_VARIANTS else None
        super().__init__(case, base_variant, device=device, cube_tile=CUBE_TILE,
                         pack_tile=pack_tile, word_vector=word_vector)
        self.variant = variant
        if self.tiled_scratch:
            from tiled_scratch import launch_cube_tiled, launch_decode_u8_tiled, scratch_shape

            width = self.decoded_scratch.shape[0]
            shape = scratch_shape(self.columns, width, self.cube_tile)
            self.decoded_scratch = self.decoded_scratch.view(shape)
            self._launch_tiled_decoder = launch_decode_u8_tiled
            self._launch_tiled_cube = launch_cube_tiled

    def call_unpack(self):
        """Fill the existing INT8 staging buffer using the offline packed weights."""
        if self.tiled_scratch:
            return self._launch_tiled_decoder(
                self.weight_packed, self.decoded_scratch, self.columns, self.pack_tile, self.cube_tile,
            )
        return super().call_unpack()

    def _launch_cube(self, buffers, rows):
        signed_input, raw_dot = buffers["signed_input"], buffers["raw_dot"]
        n = self.columns
        if self.tiled_scratch:
            return self._launch_tiled_cube(signed_input, self.decoded_scratch, raw_dot, rows, n, self.cube_tile)
        bm, bn, bk = self.cube_tile
        grid = (triton.cdiv(rows, bm), triton.cdiv(n, bn))
        weight = self.decoded_scratch if self.staged else self.weight_i8
        return _cube[grid](signed_input, weight, raw_dot, rows, n, bm, bn, bk, enable_fp_fusion=False)

    def call_cube(self):
        """Launch only Cube. The activation and staged scratch must already be populated."""
        return self._launch_cube(self.buffers["irq"], self.rows)

    def _launch_dot(self, buffers, rows):
        if self.staged:
            self.call_unpack()
        return self._launch_cube(buffers, rows)

    def weight_metadata(self):
        metadata = super().weight_metadata()
        if self.staged:
            layout = "[N tile, K tile, K lane, N lane]" if self.tiled_scratch else "[K, N] row-major"
            metadata.update(scratch_layout=layout, scratch_shape=list(self.decoded_scratch.shape))
        else:
            metadata.update(scratch_layout=None, scratch_shape=None)
        return metadata
