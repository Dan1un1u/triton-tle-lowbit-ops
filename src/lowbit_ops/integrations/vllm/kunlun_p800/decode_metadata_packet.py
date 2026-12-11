"""Pack changing single-token metadata into one transfer on the P800."""

import torch
import triton
import triton.language as tl

from decode_metadata_reuse import DecodeMetadataReuse


@triton.jit
def publish_packet(values, ids, positions, computed, lengths, slots, prefix, HAS_PREFIX: tl.constexpr):
    token = tl.load(values)
    position = tl.load(values + 1)
    slot = tl.load(values + 2)
    tl.store(ids, token)
    tl.store(positions, position)
    tl.store(computed, position)
    tl.store(lengths, position + 1)
    tl.store(slots, slot)
    if HAS_PREFIX:
        tl.store(prefix + 1, position + 1)


class DecodeMetadataPacket(DecodeMetadataReuse):
    def __init__(self, runner):
        super().__init__(runner)
        self.force_validation = False
        self.packet_enabled = False
        self.used_packet = False
        self.publish_attention_prefix = False
        self.attention_prefix = torch.zeros(2, dtype=torch.int32, device=runner.device)
        self.prepare_ready = None
        self.host_packet = torch.empty((256, 3), dtype=torch.int64, pin_memory=True)
        self.host_np = self.host_packet.numpy()
        self.device_packet = torch.empty(3, dtype=torch.int64, device=runner.device)
        self.optimistic_cpu = runner.optimistic_seq_lens_cpu.numpy()

    def set_mode(self, mode):
        if mode not in {"reuse", "packet", "verify_packet"}:
            raise ValueError(mode)
        super().set_mode("reuse")
        self.packet_enabled = mode != "reuse"
        self.force_validation = mode == "verify_packet"
        self.prepare_ready = None

    def normal(self, scheduler_output, scheduled):
        result = super().prepare_inputs(scheduler_output, scheduled)
        self.prepare_ready = None
        if self.packet_enabled and self.last is not None:
            table = self.block_table.block_tables[0]
            self.prepare_ready = (self.last, table.block_table.np[0].tobytes(), result)
        return result

    def prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        self.used_packet = False
        runner = self.runner
        batch = runner.input_batch
        if not (self.packet_enabled and self.prepare_ready is not None
                and scheduler_output.total_num_scheduled_tokens == 1
                and batch.num_reqs == 1 and not scheduler_output.scheduled_spec_decode_tokens
                and not runner.use_async_scheduling and batch.block_table is self.block_table
                and len(self.block_table.block_tables) == 1 and runner.seq_lens.numel() == 1
                and not runner.uses_mrope and not runner.uses_xdrope_dim
                and not runner.lora_config and not runner.enable_prompt_embeds
                and runner.num_accepted_tokens_event is None
                and not batch.req_prompt_embeds):
            return self.normal(scheduler_output, num_scheduled_tokens)
        (prev_req, prev_pos), previous_table, previous_result = self.prepare_ready
        pos = int(batch.num_computed_tokens_cpu[0])
        req_id = batch.req_ids[0]
        table = self.block_table.block_tables[0]
        if (prev_req != req_id or prev_pos + 1 != pos
                or pos // table.block_size >= table.block_table.np.shape[1]
                or table.pcp_world_size != 1 or table.dcp_world_size != 1
                or pos < int(batch.num_prompt_tokens[0])
                or pos + 1 < runner.requests[req_id].num_tokens
                or previous_table != table.block_table.np[0].tobytes()):
            return self.normal(scheduler_output, num_scheduled_tokens)

        block = int(table.block_table.np[0,pos // table.block_size])
        if block < 0:
            return self.normal(scheduler_output, num_scheduled_tokens)
        token = int(batch.token_ids_cpu[0,pos])
        slot = block * table.block_size + pos % table.block_size
        index = pos % self.host_packet.size(0)
        self.host_np[index] = token, pos, slot
        dynamic_tensors = (runner.input_ids.gpu, runner.positions, runner.num_computed_tokens,
                           runner.seq_lens, table.slot_mapping.gpu)
        if self.force_validation:
            expected_indices, spec = super().prepare_inputs(scheduler_output, num_scheduled_tokens)
            assert spec is None
            assert torch.equal(previous_result[0], expected_indices)
            expected = [t.clone() for t in dynamic_tensors]
            expected_optimistic = self.optimistic_cpu.copy()

        runner.input_ids.np[0] = token
        self.optimistic_cpu[0] = pos + 1
        runner._compute_prev_positions(1)
        self.device_packet.copy_(self.host_packet[index], non_blocking=True)
        publish_packet[(1,)](
            self.device_packet, *dynamic_tensors, self.attention_prefix, self.publish_attention_prefix
        )
        self.used_packet = True
        if self.force_validation:
            assert all(torch.equal(t, ref) for t,ref in zip(dynamic_tensors, expected, strict=True))
            assert (self.optimistic_cpu == expected_optimistic).all()
            assert int(runner.input_ids.np[0]) == token
            self.counters["packet_verified"] += 1
        else:
            self.counters["steps"] += 1

        self.last = (req_id, pos)
        self.prepare_ready = (self.last, previous_table, previous_result)
        self.counters["packet_steps"] += 1
        return previous_result

