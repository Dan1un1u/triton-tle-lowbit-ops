"""Stage entry points for the measured full-chain W4A8 projection paths."""

from bench_full_chain import pipeline_class


def stage_pipeline_class():
    import triton

    from kernels import _project_to_u8
    from split_front import _pack_a8, _reduce_a8
    from tiled_scratch import launch_cube_tiled, launch_decode_u8_tiled

    full_pipeline = pipeline_class()

    class StagePipeline(full_pipeline):
        def _launch_quantize(self, buffers, rows):
            return _pack_a8[(rows,)](
                buffers["x"], buffers["signed_input"], self.sx, self.zx, enable_fp_fusion=False,
            )

        def _launch_rho(self, buffers, rows):
            return _reduce_a8[(rows,)](
                buffers["signed_input"], buffers["square_sum"], buffers["rho_q16"],
                self.lut, self.zx, self.eps_q8, enable_fp_fusion=False,
            )

        def _launch_input(self, buffers, rows):
            if self.rms_fused:
                return super()._launch_input(buffers, rows)
            self._launch_quantize(buffers, rows)
            self._launch_rho(buffers, rows)

        call_front = full_pipeline.call_input

        def call_quantize_only(self):
            """Write A8 codes from the unfused front end's FP32 residual."""
            if self.rms_fused:
                raise ValueError("This path generates A8 and rho in a single fused launch")
            return self._launch_quantize(self.buffers["irq"], self.rows)

        def call_rho_only(self):
            """Read pre-populated A8 codes and write square sums and Q16 rho."""
            if self.rms_fused:
                raise ValueError("This path generates A8 and rho in a single fused launch")
            return self._launch_rho(self.buffers["irq"], self.rows)

        def call_unpack(self):
            """Decode the staged W4 weights to the same tiled scratch as the full path."""
            if not self.staged:
                raise ValueError("Standalone unpack requires the staged projection")
            return launch_decode_u8_tiled(
                self.weight_packed, self.decoded_scratch, self.columns, self.pack_tile, self.cube_tile,
            )

        call_unpack_only = call_unpack

        def _launch_cube(self, buffers, rows):
            return launch_cube_tiled(
                buffers["signed_input"], self.decoded_scratch, buffers["raw_dot"],
                rows, self.columns, self.cube_tile,
            )

        def call_cube_only(self):
            """Read pre-populated A8 and INT8 tiles and write the INT32 projection."""
            if not self.staged:
                raise ValueError("Standalone Cube requires the staged projection")
            return self._launch_cube(self.buffers["irq"], self.rows)

        def _launch_dot(self, buffers, rows):
            if not self.staged:
                return super()._launch_dot(buffers, rows)
            self.call_unpack()
            return self._launch_cube(buffers, rows)

        def _launch_epilogue(self, buffers, rows):
            n = self.columns
            block = self.epilogue_block or (512 if rows == 1 else 2048)
            return _project_to_u8[(rows, triton.cdiv(n, block))](
                buffers["raw_dot"], self.correction, buffers["rho_q16"], self.multipliers,
                buffers["u8"], self.sy, self.zy, n, block, True, self.split32, enable_fp_fusion=False,
            )

        def call_epilogue(self):
            """Read pre-populated INT32 projection and Q16 rho and write U8 output."""
            return self._launch_epilogue(self.buffers["irq"], self.rows)

        def _call(self, scheme, buffers, rows):
            if scheme != "irq":
                raise ValueError("Projection variants run the fixed-point IRQ path")
            self._launch_input(buffers, rows)
            compiled = self._launch_dot(buffers, rows)
            self._launch_epilogue(buffers, rows)
            return compiled

    return StagePipeline
