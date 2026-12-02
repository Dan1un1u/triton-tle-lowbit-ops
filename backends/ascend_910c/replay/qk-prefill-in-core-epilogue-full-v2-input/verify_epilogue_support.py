"""Observe the graph's device flags after epilogue fallback preparation."""
from unittest.mock import patch

from quant_attention import attention_ascend_carried as carried
from verify_headwise import capture


class ObservedBuilder:
    def __init__(self, kernel):
        self.kernel = kernel
        self.flags = None

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def observed(raw_flags, flags, *args, **options):
            self.flags = flags
            return launch(raw_flags, flags, *args, **options)

        return observed


def observe_fused_flags(call, linked, entry_module, batches):
    builder = ObservedBuilder(entry_module.prepare_epilogue_fallback_tiles)
    before = linked.launches
    with (patch.object(carried, "token_prefill_carried", linked),
          patch.object(entry_module, "prepare_epilogue_fallback_tiles", builder)):
        graph = capture(call)
    assert linked.launches - before >= batches and builder.flags is not None
    return graph, builder.flags
