"""Time real Decode graph boundaries with native event-record nodes on CoreX."""

import ctypes as c
import math
from collections import Counter, defaultdict
from functools import cache, partial, wraps

import torch

STEPS = {1, 19, 37, 55, 73, 91, 109, 127}
Ptr = c.c_void_p
Size = c.c_size_t
_graph_samples = []
_graphs = {}
_active = None


@cache
def runtime():
    return c.CDLL("libcudart.so")


def call(name, *args):
    status = getattr(runtime(), name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def get_nodes(getter, handle):
    count = Size()
    call(getter, Ptr(handle), None, c.byref(count))
    if not count.value:
        return ()
    nodes = (Ptr * count.value)()
    call(getter, Ptr(handle), nodes, c.byref(count))
    return tuple(nodes)


def capture_frontier(stream):
    status, graph_id, graph = c.c_int(), c.c_uint64(), Ptr()
    dependencies, count = c.POINTER(Ptr)(), Size()
    call(
        "cudaStreamGetCaptureInfo_v2",
        Ptr(stream.cuda_stream),
        c.byref(status),
        c.byref(graph_id),
        c.byref(graph),
        c.byref(dependencies),
        c.byref(count),
    )
    if status.value != 1 or not graph.value:
        raise RuntimeError(f"missing active graph capture: {status.value}")
    return graph.value, tuple(sorted(dependencies[i] for i in range(count.value)))


class GraphScopes:
    def __init__(self):
        self.stream = torch.cuda.current_stream()
        self.handle = None
        self.marks = []
        self.categories = ["other"]
        self.stack = ["other"]
        self.calls = Counter()
        self.events = []
        self.before = torch.cuda.Event(enable_timing=True)
        self.after = torch.cuda.Event(enable_timing=True)
        self.frontier()

    def frontier(self):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Decode scope left its capturing stream")
        handle, dependencies = capture_frontier(self.stream)
        if self.handle is None:
            self.handle = handle
        elif self.handle != handle:
            raise RuntimeError("Decode scope changed its capture graph")
        self.marks.append(dependencies)

    def transition(self, category, entering):
        if entering:
            self.calls[category] += 1
            self.stack.append(category)
        elif self.stack.pop() != category:
            raise RuntimeError(f"unbalanced Decode scope {category}")
        if self.categories[-1] != self.stack[-1]:
            self.frontier()
            self.categories.append(self.stack[-1])

    def finish_capture(self):
        if self.stack != ["other"]:
            raise RuntimeError(f"unclosed Decode scopes: {self.stack}")
        self.frontier()

    def attach(self, graph):
        raw = graph.raw_cuda_graph()
        if raw != self.handle:
            raise RuntimeError("graph handle changed after capture")
        roots = get_nodes("cudaGraphGetRootNodes", raw)
        original = set(get_nodes("cudaGraphGetNodes", raw))
        unique = tuple(dict.fromkeys(self.marks))
        if not roots or any(node not in original for deps in unique for node in deps):
            raise RuntimeError(
                "captured boundaries are missing from the completed graph"
            )
        self.original_nodes = len(original)
        children = {
            node: get_nodes("cudaGraphNodeGetDependentNodes", node)
            for node in {node for deps in unique for node in deps}
        }
        events = {deps: torch.cuda.Event(enable_timing=True) for deps in unique}
        for event in events.values():
            event.record()
        for deps, event in events.items():
            successors = (
                sorted({child for node in deps for child in children[node]} - set(deps))
                if deps
                else roots
            )
            node = Ptr()
            call(
                "cudaGraphAddEventRecordNode",
                c.byref(node),
                Ptr(raw),
                (Ptr * len(deps))(*deps),
                Size(len(deps)),
                Ptr(event.cuda_event),
            )
            if successors:
                call(
                    "cudaGraphAddDependencies",
                    Ptr(raw),
                    (Ptr * len(successors))(*([node.value] * len(successors))),
                    (Ptr * len(successors))(*successors),
                    Size(len(successors)),
                )
        graph.instantiate()
        self.unique_marks = len(events)
        self.events = [events[deps] for deps in self.marks]

    def sample(self, step):
        self.after.record()
        self.after.synchronize()
        outer = float(self.before.elapsed_time(self.after))
        origin = self.events[0]
        stamps = [float(origin.elapsed_time(event)) for event in self.events]
        isolated = defaultdict(float)
        # The outer interval also contains host descheduling. Never abort one TP rank
        # while its peer is about to enter another collective. Reject flagged samples
        # during offline parsing on both ranks together, keeping all raw timings.
        valid = (
            bool(stamps)
            and all(math.isfinite(value) for value in stamps)
            and 0.8 * outer < stamps[-1] < 1.005 * outer
        )
        for category, left, right in zip(self.categories, stamps, stamps[1:]):
            if right < left:
                valid = False
            isolated[category] += right - left
        if (
            self.calls["attention_kv"] != 48
            or self.calls["projection"] != 96
            or self.calls["moe"] != 48
            or not self.calls["tp"]
        ):
            raise RuntimeError(
                f"incomplete Transformer scope coverage: {dict(self.calls)}"
            )
        return {
            "step": step,
            "valid": valid,
            "outer_ms": outer,
            "graph_ms": stamps[-1],
            "exclusive_ms": dict(isolated),
            "calls": dict(self.calls),
            "event_nodes": self.unique_marks,
            "unmodified_nodes": self.original_nodes,
        }


def transition(category, entering):
    if _active is not None:
        _active.transition(category, entering)


def annotate(module, category):
    module.register_forward_pre_hook(lambda mod, args: transition(category, True))
    module.register_forward_hook(lambda mod, args, result: transition(category, False))


def wrap_group_method(method):
    @wraps(method)
    def measured(*args, **kwargs):
        key = "tp_moe" if _active is not None and "moe" in _active.stack else "tp"
        transition(key, True)
        result = method(*args, **kwargs)
        transition(key, False)
        return result

    return measured


def install():
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    from vllm_fl.compilation.graph import Graph

    from vllm_fl.ops.fused_moe import router as fl_router

    topk = fl_router.fused_topk

    @wraps(topk)
    def measure_topk(*args, **kwargs):
        transition("topk", True)
        value = topk(*args, **kwargs)
        transition("topk", False)
        return value

    fl_router.fused_topk = measure_topk
    graph_cls = torch.cuda.CUDAGraph
    begin, end = graph_cls.capture_begin, graph_cls.capture_end
    layer_init = Qwen3MoeDecoderLayer.__init__

    @wraps(layer_init)
    def measured_layer(layer, *args, **kwargs):
        layer_init(layer, *args, **kwargs)
        attn = layer.self_attn
        for module in (attn.qkv_proj, attn.o_proj):
            annotate(module, "projection")
        for module in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            attn.q_norm,
            attn.k_norm,
            attn.rotary_emb,
        ):
            annotate(module, "norm_rope")
        annotate(attn.attn, "attention_kv")
        annotate(layer.mlp, "moe")
        if hasattr(layer.mlp, "gate"):
            annotate(layer.mlp.gate, "router")

    @wraps(begin)
    def measured_begin(graph, *args, **kwargs):
        global _active
        result = begin(graph, *args, **kwargs)
        _active = GraphScopes()
        return result

    @wraps(end)
    def measured_end(graph, *args, **kwargs):
        global _active
        marks = _active
        marks.finish_capture()
        _active = None
        result = end(graph, *args, **kwargs)
        if marks.calls["attention_kv"]:
            marks.attach(graph)
            _graphs[graph] = marks
        return result

    Qwen3MoeDecoderLayer.__init__ = measured_layer
    Graph.graph = staticmethod(partial(graph_cls, keep_graph=True))
    graph_cls.capture_begin = measured_begin
    graph_cls.capture_end = measured_end
    for method in ("all_reduce", "all_gather", "reduce_scatter"):
        setattr(
            GroupCoordinator,
            method,
            wrap_group_method(getattr(GroupCoordinator, method)),
        )


def begin_request():
    _graph_samples.clear()


def before_replay(graph, step):
    if step in STEPS:
        _graphs[graph].before.record()


def record_replay(graph, step):
    if step in STEPS:
        _graph_samples.append(_graphs[graph].sample(step))


def finish_request():
    if {sample["step"] for sample in _graph_samples} != STEPS or len(
        _graph_samples
    ) != len(STEPS):
        raise RuntimeError("Decode profiling missed expected graph replays")
    return list(_graph_samples)
