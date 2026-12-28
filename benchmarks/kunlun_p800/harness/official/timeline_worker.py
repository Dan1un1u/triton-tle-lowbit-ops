"""Mark the scheduled chunks without changing any operator dispatch."""
from contextlib import nullcontext

from p800_official_benchmark import AuditWorker


class TimelineMixin:
    def install_timeline(self, arm):
        import torch

        self._timeline_arm = arm.upper()
        self._timeline_traced = False
        self._timeline_events = []
        runner = self.model_runner
        execute_model = runner.execute_model

        model_forward = runner._model_forward
        compute_logits = runner.model.compute_logits
        self._profile_decode_phase = None

        def timed_call(kind, fn, args, kwargs):
            phase = self._profile_decode_phase
            if phase is None:
                return fn(*args, **kwargs)
            with torch.cuda.nvtx.range(f"P800_DECODE_{kind}_{phase}"):
                return fn(*args, **kwargs)

        def marked_forward(*args, **kwargs):
            return timed_call("FORWARD", model_forward, args, kwargs)

        def marked_logits(*args, **kwargs):
            return timed_call("LOGITS", compute_logits, args, kwargs)

        runner._model_forward = marked_forward
        runner.model.compute_logits = marked_logits

        def add_marker(name, marker):
            method = getattr(runner, name, None)
            if method is None:
                return
            def wrapped(*args, **kwargs):
                return timed_call(marker, method, args, kwargs)
            setattr(runner, name, wrapped)

        for name, marker in (("_update_states", "STATE"), ("_prepare_inputs", "INPUTS"),
                             ("_build_attention_metadata", "ATTN_METADATA"),
                             ("_preprocess", "PREPROCESS"), ("_sample", "SAMPLE")):
            add_marker(name, marker)

        def execute(scheduler_output, *args, **kwargs):
            count = scheduler_output.total_num_scheduled_tokens
            if not (self._p800_active and count):
                return execute_model(scheduler_output, *args, **kwargs)

            index = len(self._timeline_events)
            if count > 1:
                assert count == 8192 and index < 4
                phase = f"P{index + 1}"
            else:
                assert index >= 4
                phase = f"D{index - 3:03d}"
            traced = self._timeline_traced
            deferred = bool(traced)
            label_arm = self._timeline_arm
            label = f"P800_TIMELINE_{label_arm}_{phase}"
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if traced and not deferred:
                torch.cuda.synchronize()
            with torch.cuda.nvtx.range(label) if traced else nullcontext():
                with torch.cuda.nvtx.range(f"P800_BOUNDARY_BEGIN_{label_arm}_{phase}") if traced else nullcontext():
                    start.record()
                self._p800_vocab_decode_step = count == 1
                self._profile_decode_phase = f"{label_arm}_{phase}" if traced and count == 1 else None
                try:
                    result = execute_model(scheduler_output, *args, **kwargs)
                finally:
                    self._p800_vocab_decode_step = False
                    self._profile_decode_phase = None
                with torch.cuda.nvtx.range(f"P800_BOUNDARY_END_{label_arm}_{phase}") if traced else nullcontext():
                    end.record()
                if traced and not deferred:
                    end.synchronize()
            self._timeline_events.append((phase, int(count), start, end))
            return result

        sample_tokens = getattr(runner, "sample_tokens", None)
        if sample_tokens is not None:
            def marked_sample(*args, **kwargs):
                if not (self._p800_active and self._timeline_traced and self._timeline_events):
                    return sample_tokens(*args, **kwargs)
                phase = self._timeline_events[-1][0]
                with torch.cuda.nvtx.range(f"P800_SAMPLE_TOKENS_{self._timeline_arm}_{phase}"):
                    return sample_tokens(*args, **kwargs)
            runner.sample_tokens = marked_sample
        runner.execute_model = execute
        return self.rank

    def prepare_timeline(self, traced):
        self._timeline_traced = traced
        self._timeline_events.clear()
        return self.rank

    def read_timeline(self):
        import torch

        torch.cuda.synchronize()
        events = [(stage, count, start.elapsed_time(end))
                  for stage, count, start, end in self._timeline_events]
        assert len(events) == 131 and [x[1] for x in events[:4]] == [8192]*4
        assert all(count == 1 for _, count, _ in events[4:])
        return events


class OfficialTimelineWorker(TimelineMixin, AuditWorker):
    def set_p800_natural_sampling(self, enabled):
        self._p800_natural_sampling = bool(enabled)
        return self.rank
