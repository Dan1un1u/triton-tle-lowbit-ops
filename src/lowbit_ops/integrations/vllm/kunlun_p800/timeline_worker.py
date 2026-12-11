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
            label = f"P800_TIMELINE_{self._timeline_arm}_{phase}"
            traced = self._timeline_traced
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if traced:
                torch.cuda.synchronize()
            with torch.cuda.nvtx.range(label) if traced else nullcontext():
                start.record()
                self._p800_vocab_decode_step = count == 1
                self._profile_decode_phase = phase if traced and count == 1 else None
                try:
                    result = execute_model(scheduler_output, *args, **kwargs)
                finally:
                    self._p800_vocab_decode_step = False
                    self._profile_decode_phase = None
                end.record()
                if count == 1 and self._p800_router["mode"] == "verify":
                    from decode_router_projection import collect_router_step

                    collect_router_step(self)
                if traced:
                    end.synchronize()
            self._timeline_events.append((phase, int(count), start, end))
            return result

        runner.execute_model = execute
        return self.rank

    def install_decode_metadata_reuse(self):
        from decode_metadata_packet import DecodeMetadataPacket

        self._decode_metadata_reuse = DecodeMetadataPacket(self.model_runner)
        return self.rank

    def set_decode_metadata_reuse(self, mode):
        self._decode_metadata_reuse.set_mode(mode)
        return self.rank

    def read_decode_metadata_reuse(self):
        return dict(self._decode_metadata_reuse.counters)

    def prepare_timeline(self, traced):
        self._timeline_traced = traced
        self._timeline_events.clear()
        self._p800_router["rows"].clear()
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
    pass
