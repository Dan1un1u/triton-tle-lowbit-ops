"""Toggle the exact inactive profiling wrappers on a single captured Decode graph."""

from lowbit_ops.integrations.vllm.hygon_bw1000 import bw1000_profile_worker as profiling

from lowbit_ops.integrations.vllm.hygon_bw1000 import bw1000_qkv_closed_worker as closed

Worker = closed.Worker
ABSENT = object()


class _ExistingRequestAudit:
    def install_native_audit(self, tokens):
        return self._request_evidence.copy()


class Audit(profiling.ProfilingMixin, _ExistingRequestAudit, closed.Audit):
    def install_native_audit(self, tokens):
        self._request_evidence = closed.Audit.install_native_audit(self, tokens)
        self._scope_entries = []
        runner = self.model_runner
        before_execute = vars(runner)["execute_model"]
        annotate = profiling.annotate

        def track(owner, attribute, label, worker):
            before = vars(owner).get(attribute, ABSENT)
            attached = annotate(owner, attribute, label, worker)
            if attached:
                self._scope_entries.append((owner, attribute, before, vars(owner)[attribute]))
            return attached

        profiling.annotate = track
        try:
            evidence = super().install_native_audit(tokens)
        finally:
            profiling.annotate = annotate
        self._scope_entries.append((runner, "execute_model", before_execute, vars(runner)["execute_model"]))
        self._scopes_enabled = True
        evidence["profiling_wrappers"] = len(self._scope_entries)
        return evidence

    def set_profiling_wrappers(self, enabled):
        if self._bw_profiler is not None or self._bw1000_active:
            raise RuntimeError("Profiling wrappers can change only between completed requests")
        if self._scopes_enabled != enabled:
            for owner, attribute, original, attached in self._scope_entries:
                value = attached if enabled else original
                if value is ABSENT:
                    delattr(owner, attribute)
                else:
                    setattr(owner, attribute, value)
            self._scopes_enabled = enabled
        return {"enabled": enabled, "scopes": len(self._scope_entries)}
