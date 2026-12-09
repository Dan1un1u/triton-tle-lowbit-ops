"""Select the validated packed-value and full-key-load Decode kernel before graph capture."""

from pathlib import Path

import torch
from lowbit_ops.integrations.vllm.hygon_bw1000 import bw1000_matrix_value_worker as matrix

from lowbit_ops.backends.hygon_bw1000.matrix_value_decode import load_matrix_value_decode
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_scope_toggle_worker import Audit as FrozenAudit, Worker as Frozen


class Worker(Frozen):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self._packed_k_capture_hits = 0
        original = matrix._wave
        chosen = load_matrix_value_decode(Path("/work/libbw1000-attention-decode-fragment-mask.so"))

        def selected(*operands):
            *inputs, pages_per_part, mode = operands
            if (pages_per_part, mode) == (2, 3):
                if matrix.pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
                    self._packed_k_capture_hits += 1
                return chosen(*inputs, pages_per_part, 5)
            return original(*operands)

        matrix._wave = selected
        return result


class Audit(FrozenAudit):
    def portable_capture(self):
        data = super().portable_capture()
        hits = self._packed_k_capture_hits
        if hits != data["matrix_key_decode"] or hits != 48:
            raise RuntimeError(f"Expected 48 packed-K Decode graph calls, observed {hits}")
        return dict(data, packed_k_decode=hits)
