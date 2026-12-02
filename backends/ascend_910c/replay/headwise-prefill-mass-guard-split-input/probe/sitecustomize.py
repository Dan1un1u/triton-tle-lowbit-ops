"""Sample device-side eligibility during the benchmark warm-up request."""

from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys


def trace_guard(module, marker, layers):
    from score_probe import ObservedPrefix

    original = module.check_prefix_mass
    seen = {keys: [] for keys in (8192, 16384, 24576, 32768)}

    def observe(flags, tiles, queries, keys, lengths):
        values = seen.get(keys)
        if values is None or len(values) == layers or not marker.is_file():
            return
        length = min(int(lengths.cpu()[0]), keys)
        skip = max(0, (256 - (length - queries) - 1 + 63) // 64)
        measured = flags.detach().cpu().view(-1, tiles, 2)[:, skip:].all(-1)
        admitted = int(measured.sum())
        total = measured.numel()
        values.append((admitted, total))
        if len(values) == layers:
            from vllm.distributed import get_tensor_model_parallel_rank

            print(
                f"FLAGOS_MASS_GUARD_WARM rank={get_tensor_model_parallel_rank()} kv={keys} layers={layers} "
                f"accepted_tiles={sum(a for a, _ in values)} prefix_tiles={sum(t for _, t in values)} "
                f"fully_admitted_layers={sum(a == t for a, t in values)}",
                flush=True,
            )
            if all(len(v) == layers for v in seen.values()):
                module.check_prefix_mass = original

    module.check_prefix_mass = ObservedPrefix(original, observe)


class GuardObserverLoader(Loader):
    def __init__(self, original, marker, layers):
        self.original = original
        self.marker = marker
        self.layers = layers

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        trace_guard(module, self.marker, self.layers)

    def __getattr__(self, name):
        return getattr(self.original, name)


class GuardObserverFinder(MetaPathFinder):
    def __init__(self, marker, layers):
        self.marker = marker
        self.layers = layers

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "quant_attention.attention_ascend_carried":
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = GuardObserverLoader(spec.loader, self.marker, self.layers)
            sys.meta_path.remove(self)
        return spec


marker = os.environ.get("FLAGOS_BENCH_GUARD_MARKER")
if marker:
    sys.meta_path.insert(0, GuardObserverFinder(Path(marker), int(os.environ["FLAGOS_BENCH_GUARD_LAYERS"])))
