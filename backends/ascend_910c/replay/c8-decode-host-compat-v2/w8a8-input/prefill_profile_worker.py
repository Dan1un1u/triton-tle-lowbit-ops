"""Capture the four run-time prefill chunks without changing the model path."""
from pathlib import Path
from time import perf_counter_ns

import torch
import torch_npu

from e2e_bench_common import CHUNK
from single_route_worker import SingleRouteWorker


class PrefillProfileWorker(SingleRouteWorker):
    def load_model(self):
        self._prefill_rows = None
        self._prefill_trace = False
        self._prefill_pending = None
        self._prefill_profiler = None
        return super().load_model()

    def flagos_start_prefill_profile(self, raw_trace=False):
        assert self._prefill_rows is None and self._prefill_pending is None
        self._prefill_rows = []
        self._prefill_trace = raw_trace
        return self.rank

    def _profile_chunk(self, ordinal):
        path = Path("/result") / "prefill-traces" / f"rank{self.rank}" / f"chunk{ordinal}"
        api = torch_npu.profiler
        options = api._ExperimentalConfig(
            profiler_level=api.ProfilerLevel.Level1, aic_metrics=api.AiCMetrics.AiCoreNone,
            data_simplification=False,
        )
        torch.npu.synchronize()
        profiler = api.profile(
            activities=[api.ProfilerActivity.NPU],
            schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=api.tensorboard_trace_handler(str(path), analyse_flag=False),
            experimental_config=options,
        )
        profiler.__enter__()
        self._prefill_profiler = profiler

    def execute_model(self, scheduler_output):
        if self._prefill_rows is None or scheduler_output.total_num_scheduled_tokens != CHUNK:
            return super().execute_model(scheduler_output)
        assert self._prefill_pending is None
        ordinal = len(self._prefill_rows) + 1
        if self._prefill_trace:
            self._profile_chunk(ordinal)
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        entered = perf_counter_ns()
        result = super().execute_model(scheduler_output)
        row = {"chunk": ordinal, "tokens": CHUNK, "worker_execute_us": (perf_counter_ns() - entered) / 1000}
        self._prefill_pending = row, begin, end
        if result is not None:
            self._finish_prefill_chunk(0)
        return result

    def sample_tokens(self, grammar_output):
        if self._prefill_pending is None:
            return super().sample_tokens(grammar_output)
        entered = perf_counter_ns()
        result = super().sample_tokens(grammar_output)
        self._finish_prefill_chunk((perf_counter_ns() - entered) / 1000)
        return result

    def _finish_prefill_chunk(self, sampling_us):
        row, begin, end = self._prefill_pending
        end.record()
        row["worker_sample_us"] = sampling_us
        self._prefill_rows.append((row, begin, end))
        self._prefill_pending = None
        if self._prefill_profiler is not None:
            torch.npu.synchronize()
            self._prefill_profiler.step()
            self._prefill_profiler.__exit__(None, None, None)
            self._prefill_profiler = None
            print("FLAGOS_PREFILL_TRACE_READY", self.rank, row["chunk"], flush=True)

    def flagos_finish_prefill_profile(self):
        from e2e_bench_common import INPUT_TOKENS

        assert self._prefill_pending is None and self._prefill_rows is not None
        assert len(self._prefill_rows) == INPUT_TOKENS // CHUNK, self._prefill_rows
        torch.npu.synchronize()
        previous = None
        chunks = []
        for row, begin, end in self._prefill_rows:
            row["device_ms"] = begin.elapsed_time(end)
            row["inter_chunk_ms"] = previous.elapsed_time(begin) if previous is not None else None
            previous = end
            chunks.append(row)
        self._prefill_rows = None
        self._prefill_trace = False
        return {"rank": self.rank, "chunks": chunks}
