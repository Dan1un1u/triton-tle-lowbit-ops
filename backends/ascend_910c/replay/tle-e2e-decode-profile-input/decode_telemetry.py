"""Collect light host timing, stream events, and three device-only ACLGraph traces."""
from pathlib import Path
from time import perf_counter_ns
import json
import os

import torch
import torch_npu
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from decode_prefix_worker import DecodeProfileWorker


SAMPLED_STEPS = (9, 57, 105)


class TimedAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._schedule_samples = []
        self._update_samples = []
        arm = os.environ["FLAGOS_DECODE_ARM"]
        self._trace_file = Path("/result") / f"{arm}-scheduler.jsonl"

    def schedule(self):
        start = perf_counter_ns()
        result = super().schedule()
        end = perf_counter_ns()
        if result.total_num_scheduled_tokens:
            self._schedule_samples.append([result.total_num_scheduled_tokens, start, end])
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        start = perf_counter_ns()
        result = super().update_from_output(scheduler_output, model_runner_output)
        end = perf_counter_ns()
        if scheduler_output.total_num_scheduled_tokens:
            self._update_samples.append([scheduler_output.total_num_scheduled_tokens, start, end])
        if any(item.finish_reason is not None for batch in result.values() for item in batch.outputs):
            trace = {"schedule": self._schedule_samples, "update": self._update_samples}
            with self._trace_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(trace) + "\n")
            self._schedule_samples = []
            self._update_samples = []
        return result


class TelemetryWorker(DecodeProfileWorker):
    def load_model(self):
        self._record_steps = None
        self._record_traces = False
        self._pending_step = None
        self._profile_handle = None
        super().load_model()

    def flagos_start_decode_telemetry(self, traces=False):
        assert self._pending_step is None and self._record_steps is None
        self._record_steps = []
        self._record_traces = traces
        return self.rank

    def _start_profiler(self, ordinal):
        arm = os.environ["FLAGOS_DECODE_ARM"]
        path = Path("/result") / "traces" / arm / f"rank{self.rank}" / f"step{ordinal}"
        api = torch_npu.profiler
        config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1,
                                         aic_metrics=api.AiCMetrics.AiCoreNone, data_simplification=False)
        torch.npu.synchronize()
        self._profile_handle = api.profile(
            activities=[api.ProfilerActivity.NPU],
            schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=api.tensorboard_trace_handler(str(path), analyse_flag=False),
            experimental_config=config,
        )
        self._profile_handle.__enter__()

    def _finish_step(self, sample_us):
        row, start, finish = self._pending_step
        finish.record()
        row["worker_sample_us"] = sample_us
        self._record_steps.append((row, start, finish))
        self._pending_step = None
        if self._profile_handle is not None:
            torch.npu.synchronize()
            self._profile_handle.step()
            self._profile_handle.__exit__(None, None, None)
            self._profile_handle = None
            print("FLAGOS_DECODE_TRACE_WRITTEN", self.rank, row["step"], flush=True)

    def execute_model(self, scheduler_output):
        if self._record_steps is None or scheduler_output.total_num_scheduled_tokens != 1:
            return super().execute_model(scheduler_output)
        assert self._pending_step is None
        ordinal = len(self._record_steps) + 1
        if self._record_traces and ordinal in SAMPLED_STEPS:
            self._start_profiler(ordinal)
        start, finish = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        entered = perf_counter_ns()
        result = super().execute_model(scheduler_output)
        exited = perf_counter_ns()
        row = {"step": ordinal, "worker_execute_us": (exited - entered) / 1000}
        self._pending_step = (row, start, finish)
        if result is not None:
            self._finish_step(0.0)
        return result

    def sample_tokens(self, grammar_output):
        if self._pending_step is None:
            return super().sample_tokens(grammar_output)
        t0 = perf_counter_ns()
        result = super().sample_tokens(grammar_output)
        self._finish_step((perf_counter_ns() - t0) / 1000)
        return result

    def flagos_finish_decode_telemetry(self):
        assert self._pending_step is None and self._record_steps is not None
        torch.npu.synchronize()
        previous = None
        for row, start, end in self._record_steps:
            row["device_step_ms"] = start.elapsed_time(end)
            row["device_inter_step_ms"] = None if previous is None else previous.elapsed_time(start)
            previous = end
        out = {"rank": self.rank, "trace": self._record_traces,
               "steps": [row for row, _, _ in self._record_steps]}
        self._record_steps = None
        self._record_traces = False
        return out
