"""Alternate FIA graph updates for the single-request C8 serving recipe."""

from collections import Counter
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
import os

import torch


LAYER_COUNT = 48


def same_argument(left, right):
    if left is right:
        return True
    if isinstance(left, (list, tuple)) and type(left) is type(right):
        return len(left) == len(right) and all(same_argument(a, b) for a, b in zip(left, right))
    return isinstance(left, (bool, int, float, str)) and left == right


class C8GraphArguments:
    def __init__(self, runner):
        owner = runner.attn_backend.get_impl_cls()
        self.original = owner.update_graph_params
        self.bindings = self.original.__globals__
        self.mode = "stock"
        self.plan = None
        self.calls = self.verified_layers = 0
        self.fallbacks = Counter()
        owner.update_graph_params = staticmethod(self)

    def _arguments(self, params, workspace):
        items = []
        for param in params:
            if len(param) != 20 or param[5] != 512 or param[16] is None or param[18] is None:
                return None
            (query, key, value, _, mask, block_size, _, _, kv_heads, heads, scale, result, lse,
             _, pre, following, key_scale, key_offset, value_scale, value_offset) = param
            if key.dtype != torch.int8 or value.dtype != torch.int8:
                return None
            items.append(dict(query=query, key=key, value=value, atten_mask=mask, block_size=block_size,
                              num_key_value_heads=kv_heads, num_heads=heads, scale=scale,
                              input_layout="BNSD", sparse_mode=0, pre_tokens=pre, next_tokens=following,
                              key_antiquant_scale=key_scale, key_antiquant_offset=key_offset,
                              value_antiquant_scale=value_scale, value_antiquant_offset=value_offset,
                              key_antiquant_mode=0, value_antiquant_mode=0, workspace=workspace, out=[result, lse]))
        return items

    def __call__(self, stream, context, count, config, speculative_config=None, num_dcp_pcp_tokens=None,
                 draft_attn_metadatas=None):
        def original():
            return self.original(stream, context, count, config, speculative_config, num_dcp_pcp_tokens,
                                 draft_attn_metadatas)

        if self.mode == "stock":
            return original()
        env = self.bindings
        meta = context.attn_metadata
        extra = env["_EXTRA_CTX"]
        if (count != 1 or context.capturing or not isinstance(meta, dict) or len(meta) != LAYER_COUNT
                or speculative_config is not None or draft_attn_metadatas is not None
                or extra.is_draft_model or extra.sinks or env["using_paged_attention"](count, config)):
            self.fallbacks["unsupported_context"] += 1
            return original()
        params = env["get_graph_params"]()
        keys = env["_ATTN_KEYS_BUFFER"]
        if (params is None or keys is None or len(keys) != LAYER_COUNT
                or any(key not in meta for key in keys)):
            self.fallbacks["graph_or_metadata"] += 1
            return original()
        matrices = params.attn_params.get(count, ())
        handles = params.handles.get(count, ())
        events = params.events.get(count, ())
        if not len(matrices) == len(handles) == len(events) == LAYER_COUNT:
            self.fallbacks["graph_shape"] += 1
            return original()
        ws = params.workspaces.get(count)
        signature = (params, ws, keys, *matrices)
        if self.plan is None or not all(a is b for a, b in zip(signature, self.plan[0], strict=True)):
            args = self._arguments(matrices, ws)
            if args is None:
                self.fallbacks["non_c8_parameters"] += 1
                return original()
            self.plan = signature, args
        else:
            args = self.plan[1]
        captured_tables = hasattr(config.model_config.hf_text_config, "sliding_window")
        for key, kwargs, param in zip(keys, args, matrices, strict=True):
            attn = meta[key]
            kwargs["actual_seq_lengths"] = attn.actual_seq_lengths_q
            kwargs["actual_seq_lengths_kv"] = attn.seq_lens_list
            kwargs["block_table"] = param[3] if captured_tables else attn.block_tables
        fia = env["torch_npu"].npu_fused_infer_attention_score
        self.calls += 1
        if self.mode == "verify":
            return self._verify(original, fia, args)
        update_begin = torch.npu.graph_task_update_begin
        update_end = torch.npu.graph_task_update_end
        with torch.npu.stream(stream):
            for kw, handle, event in zip(args, handles, events, strict=True):
                update_begin(stream, handle)
                fia.out(**kw)
                update_end(stream)
                event.record(stream)

    def _verify(self, original, fia, args):
        dispatch = fia.out
        expected = iter(args)

        def compare(**observed):
            want = next(expected)
            assert want.keys() == observed.keys()
            assert all(same_argument(want[key], value) for key, value in observed.items())
            self.verified_layers += 1
            return dispatch(**observed)

        fia.out = compare
        try:
            result = original()
            assert next(expected, None) is None
            return result
        finally:
            fia.out = dispatch


def cpu_range(value):
    cpus = set()
    for part in value.strip().split(","):
        start, _, stop = part.partition("-")
        cpus.update(range(int(start), int(stop or start) + 1))
    return cpus


def worker_cores(allowed):
    for file in sorted(Path("/sys/devices/system/node").glob("node*/cpulist"),
                       key=lambda item: int(item.parent.name[4:])):
        local = sorted(allowed & cpu_range(file.read_text()))
        cores, selected = set(), []
        for cpu in local:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            siblings = topology.read_text().strip()
            if siblings not in cores:
                cores.add(siblings)
                selected.append(cpu)
            if len(selected) == 8:
                return selected
    return sorted(allowed)


class HostDecodeTest:
    def __init__(self, worker):
        self.worker = worker
        self.runner = worker.model_runner
        self.allowed = os.sched_getaffinity(0)
        self.cores = worker_cores(self.allowed)
        self.graph = C8GraphArguments(self.runner)
        self.times = []

    def select(self, mode):
        assert mode in ("stock", "arg_cache", "rank_affinity", "verify")
        self.graph.mode = {"arg_cache": "cache", "verify": "verify"}.get(mode, "stock")
        os.sched_setaffinity(0, self.cores if mode == "rank_affinity" else self.allowed)
        return self.status()

    def status(self):
        return dict(rank=self.worker.rank, allowed=len(self.allowed), cores=self.cores,
                    active=len(os.sched_getaffinity(0)), graph_calls=self.graph.calls,
                    verified_layers=self.graph.verified_layers, graph_fallbacks=dict(self.graph.fallbacks))

    def profile(self, enable):
        if enable:
            self.times = []
            self.origin = self.runner._update_full_graph_params_if_needed

            def measured(*args, **kwargs):
                w0, c0 = perf_counter_ns(), thread_time_ns()
                try:
                    return self.origin(*args, **kwargs)
                finally:
                    cpu, wall = thread_time_ns() - c0, perf_counter_ns() - w0
                    self.times.append((wall / 1000, cpu / 1000))
            self.runner._update_full_graph_params_if_needed = measured
            return self.worker.rank
        else:
            self.runner._update_full_graph_params_if_needed = self.origin
        return dict(rank=self.worker.rank, updates=self.times)
