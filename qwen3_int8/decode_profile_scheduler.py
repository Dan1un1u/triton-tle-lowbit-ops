"""Annotate the stock vLLM scheduler's CPU work."""

from torch.profiler import record_function
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class DecodeProfileScheduler(AsyncScheduler):
    def schedule(self, *args, **kwargs):
        with record_function("flagos_scheduler: schedule"):
            return super().schedule(*args, **kwargs)

    def update_from_output(self, *args, **kwargs):
        with record_function("flagos_scheduler: update_from_output"):
            return super().update_from_output(*args, **kwargs)
