"""Baseline-only adapter used for the first hardware run."""

from dataclasses import replace

import triton

from kernels import DeviceProjection, _cube, _cube_w4, projection_tiles, w4_projection_tiles


class ProjectionVariant(DeviceProjection):
    def __init__(self, case, variant, device, cube_tile=None, m_group=1):
        self.variant = variant
        if m_group != 1 or variant not in ("w4_original", "w4_resident", "w8"):
            raise ValueError(variant)
        if variant == "w4_resident":
            case = replace(case, weight_bits=8, weight_packed=None)
        super().__init__(case, device=device, cube_tile=cube_tile, integer_only=True)

    def _tile(self):
        return self.cube_tile or (
            w4_projection_tiles(self.rows) if self.variant == "w4_original"
            else projection_tiles(self.rows, self.columns)
        )

    def call(self, scheme="irq"):
        super().call(scheme)

    def call_dot(self):
        bm, bn, bk = self._tile()
        block = self.buffers["irq"]
        grid = (triton.cdiv(self.rows, bm), triton.cdiv(self.columns, bn))
        kernel, weight = (_cube_w4, self.weight_packed) if self.variant == "w4_original" else (_cube, self.weight_i8)
        return kernel[grid](block["signed_input"], weight, block["raw_dot"], self.rows, self.columns, bm, bn, bk,
                            enable_fp_fusion=False)

    def weight_metadata(self):
        weight = self.weight_packed if self.variant == "w4_original" else self.weight_i8
        return {"runtime_weight_bytes": weight.numel() * weight.element_size(),
                "weight_dtype": str(weight.dtype), "tile": self._tile(), "m_group": 1}
