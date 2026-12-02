"""Mark the start of full-batch decode in a CUDA-only trace."""

import torch
from vllm.v1.utils import compute_iteration_details
from vllm.v1.worker.gpu_worker import Worker


class DecodeProfileWorker(Worker):
    def annotate_profile(self, scheduler_output):
        scope = super().annotate_profile(scheduler_output)
        if self.profiler is not None and self.profiler.is_running:
            step = compute_iteration_details(scheduler_output)
            if (step.num_ctx_tokens, step.num_generation_requests, step.num_generation_tokens) != (0, 8, 8):
                raise RuntimeError(f"expected a pure eight-request decode step, got {step}")
            # The marker uses the model's CUDA stream and does not synchronize.
            torch.cuda._sleep(1)
        return scope
