"""Reuse unchanged input metadata for consecutive single-token XPU Decode steps."""

from collections import Counter

import torch


class DecodeMetadataReuse:
    def __init__(self, runner):
        self.runner = runner
        self.mode = "stock"
        self.active = False
        self.last = None
        self.contents = {}
        self.counters = Counter()
        self.block_table = runner.input_batch.block_table
        self.prepare = runner._prepare_inputs

        for key in (
            "query_start_loc", "discard_request_mask", "req_indices",
            "query_pos", "num_scheduled_tokens",
        ):
            self.wrap_copy(key, getattr(runner, key))

        for index, table in enumerate(self.block_table.block_tables):
            self.wrap_copy(f"block_table_{index}", table.block_table)

        self.clear_table = self.block_table.clear
        self.block_table.clear = self.invalidate_block_table
        runner._prepare_inputs = self.prepare_inputs

    def invalidate_block_table(self):
        self.contents.clear()
        return self.clear_table()

    def wrap_copy(self, key, buffer):
        original = buffer.copy_to_gpu

        def copy(n=None):
            if not self.active:
                self.contents.pop(key, None)
                return original(n)
            data = buffer.np if n is None else buffer.np[:n]
            contents = (n, data.tobytes())
            if self.contents.get(key) != contents:
                result = original(n)
                self.contents[key] = contents
                self.counters[f"copy_{key}"] += 1
                return result

            result = buffer.gpu if n is None else buffer.gpu[:n]
            if self.mode == "verify":
                source = buffer.cpu if n is None else buffer.cpu[:n]
                assert torch.equal(result.cpu(), source), key
            self.counters[f"reuse_{key}"] += 1
            return result

        buffer.copy_to_gpu = copy

    def prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        runner = self.runner
        batch = runner.input_batch
        eligible = (
            self.mode != "stock"
            and scheduler_output.total_num_scheduled_tokens == 1
            and batch.num_reqs == 1
            and batch.block_table is self.block_table
            and not runner.use_async_scheduling
            and not scheduler_output.scheduled_spec_decode_tokens
            and int(batch.num_computed_tokens_cpu[0]) >= int(batch.num_prompt_tokens[0])
        )
        if not eligible:
            self.last = None
            self.contents.clear()
            return self.prepare(scheduler_output, num_scheduled_tokens)

        key = (batch.req_ids[0], int(batch.num_computed_tokens_cpu[0]))
        if self.last != (key[0], key[1] - 1):
            self.contents.clear()
        self.last = key
        self.counters["steps"] += 1
        self.active = True
        try:
            return self.prepare(scheduler_output, num_scheduled_tokens)
        finally:
            self.active = False

    def set_mode(self, mode):
        if mode not in {"stock", "reuse", "verify"}:
            raise ValueError(mode)
        self.mode = mode
        self.active = False
        self.last = None
        self.contents.clear()
        self.counters.clear()

