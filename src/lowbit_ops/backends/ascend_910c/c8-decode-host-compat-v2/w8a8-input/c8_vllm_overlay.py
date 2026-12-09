"""Isolated vLLM-Ascend overlay for the fixed 32K single-request C8 experiment."""
from hashlib import sha256
import inspect
from pathlib import Path

import torch

import c8_logical_pages
from c8_prefill_source import verify_prefill, write_prefill

from c8_graph_kv import pack_pages, write_token
from e2e_bench_common import CHUNK, INPUT_TOKENS, LAYERS

ASCEND_ATTENTION_SHA = "2b39ed5cf22b41640c4182129873613c4be7701e8084fcb8ed6077361b82704d"
PAGE, POOL, HEADS, DIM, Q_HEADS = 128, 768, 2, 128, 16
PREFILL_PAGES = INPUT_TOKENS // PAGE
VERIFY_LAYERS = {0, 2, LAYERS - 1}


def reference_codes(values, scale):
    scale = scale.float()
    return (values.float() / torch.where(scale == 0, 1.0, scale)).round().clamp(-127, 127).to(torch.int8)


def reference_attention(query, keys, values, scale):
    q = query.float().reshape(HEADS, Q_HEADS // HEADS, DIM)
    k = keys.float().permute(1, 2, 0).contiguous()
    v = values.float().transpose(0, 1).contiguous()
    return (torch.softmax((q @ k) * scale, dim=-1) @ v).view_as(query).bfloat16()


def nz_fia_calls(module, logical_table=None, page_size=PAGE):
    def with_precision(call):
        def invoke(*args, **kwargs):
            if kwargs.get("input_layout") == "BNSD" and kwargs.get("key_antiquant_scale") is not None:
                kwargs["inner_precise"] = 1
                if logical_table is not None:
                    assert kwargs["block_size"] == page_size and kwargs["key"].shape[-2] == page_size
                    kwargs["block_table"] = logical_table
            return call(*args, **kwargs)
        return invoke

    fia = with_precision(module.npu_fused_infer_attention_score)
    fia.out = with_precision(module.npu_fused_infer_attention_score.out)
    workspace = with_precision(module._npu_fused_infer_attention_score_get_max_workspace)
    replacements = {"npu_fused_infer_attention_score": fia,
                    "_npu_fused_infer_attention_score_get_max_workspace": workspace}

    class Calls:
        def __getattr__(self, name):
            if name in replacements:
                return replacements[name]
            return getattr(module, name)

    return Calls()


class Cache:
    def __init__(self, layer, device, verify, page_size, table):
        self.layer = layer
        self.page_size, self.logical_table = page_size, table
        pool = POOL if table is None else table.numel()
        self.packed = tuple(torch.empty((pool, HEADS, DIM // 32, page_size, 32), dtype=torch.int8, device=device)
                            for _ in range(2))
        self.scales = tuple(torch.ones((HEADS, DIM), dtype=torch.bfloat16, device=device) for _ in range(2))
        self.calibrated = False
        self.use_packed = False
        self.dense_nd = None
        self.conversions = 0
        self.early_writes = 0
        self.writer_captures = 0
        self.attention_captures = 0
        layer._c8_k_aq_scale, layer._c8_v_aq_scale = (scale.view(HEADS, 1, DIM) for scale in self.scales)
        layer._c8_k_aq_offset = layer._c8_v_aq_offset = None
        self.snapshot = None
        if verify:
            self.snapshot = {
                "q": torch.empty((1, Q_HEADS, DIM), dtype=torch.bfloat16, device=device),
                "out": torch.empty((1, Q_HEADS, DIM), dtype=torch.bfloat16, device=device),
                "k": torch.empty((1, HEADS, DIM), dtype=torch.bfloat16, device=device),
                "v": torch.empty((1, HEADS, DIM), dtype=torch.bfloat16, device=device),
                "slot": torch.empty(1, dtype=torch.int64, device=device),
            }
            self.prefill_table = None
            self.native_pages = None

    def finalize_prefill(self, kv_cache, meta, pack_rows):
        table = meta.block_tables[0, :PREFILL_PAGES]
        assert table.is_contiguous() and table.shape == (PREFILL_PAGES,)
        pair = tuple(kv_cache)
        assert len(pair) == 2
        assert all(x.shape == (POOL, PAGE, HEADS, DIM) and x.is_contiguous() and x.dtype == torch.bfloat16
                   for x in pair)
        if not self.calibrated:
            for scale, x in zip(self.scales, pair, strict=True):
                data = x.index_select(0, table)
                scale.copy_((data.abs().amax(dim=(0, 1)).float() / 127.0).bfloat16())
            self.calibrated = True
        if self.dense_nd is not None:
            self.dense_nd.pack(pair,table,pack_rows)
        elif self.logical_table is None:
            pack_pages(pair, self.scales, self.packed, table, rows=pack_rows)
        else:
            c8_logical_pages.pack_pages_flat(pair, self.scales, self.packed, table, pack_rows)
        if self.snapshot is not None:
            self.prefill_table = table.cpu().long()
            spots = table[torch.tensor([0, PREFILL_PAGES - 1], device=table.device)]
            self.native_pages = tuple(cache.index_select(0, spots).cpu() for cache in pair)
        self.conversions += 1

    def write(self, values, slot):
        if self.dense_nd is not None:
            self.dense_nd.write(values,slot)
        elif self.logical_table is None:
            write_token(values, self.scales, self.packed, slot)
        else:
            c8_logical_pages.write_token(values, self.scales, self.packed, slot, INPUT_TOKENS, PAGE)

    def verify(self):
        s = {name: value.cpu() for name, value in self.snapshot.items()}
        slot = s["slot"].item()
        tail, row = divmod(slot, PAGE)
        assert 0 <= tail < POOL and row == PAGE - 2
        assert tail not in set(self.prefill_table.tolist())
        expected_pages = torch.cat((self.prefill_table, self.prefill_table.new_tensor([tail])))
        assert expected_pages.unique().numel() == PREFILL_PAGES + 1
        if self.logical_table is None:
            on_device = expected_pages.to(device=self.packed[0].device, dtype=torch.int32)
            used_count = INPUT_TOKENS + row + 1
            decoded = []
            for cache, base, new, scale in zip(self.packed, self.native_pages, (s["k"], s["v"]), self.scales, strict=True):
                arranged = cache.index_select(0, on_device).cpu().permute(0, 3, 1, 2, 4).contiguous()
                codes = arranged.view(-1, PAGE, HEADS, DIM)
                scale = scale.cpu()
                assert codes[[0, PREFILL_PAGES - 1]].equal(reference_codes(base, scale))
                assert codes[-1, row].equal(reference_codes(new[0], scale))
                decoded.append((codes.view(-1, HEADS, DIM)[:used_count].float() * scale.float()).bfloat16())
        else:
            used_count = INPUT_TOKENS + row + 1
            decoded = []
            for cache, base, new, scale in zip(self.packed, self.native_pages, (s["k"], s["v"]), self.scales, strict=True):
                scale = scale.cpu()
                logical = cache.cpu().permute(0, 3, 1, 2, 4).contiguous().view(-1, PAGE, HEADS, DIM)
                assert logical[[0, PREFILL_PAGES - 1]].equal(reference_codes(base, scale))
                assert logical[PREFILL_PAGES, row].equal(reference_codes(new[0], scale))
                decoded.append((logical.view(-1, HEADS, DIM)[:used_count].float() * scale.float()).bfloat16())
        expected = reference_attention(s["q"], *decoded, DIM ** -0.5).float()
        actual = s["out"].float()
        error = ((actual - expected).norm() / expected.norm()).item()
        assert torch.isfinite(actual).all().item() and error < 0.01, (self.layer.layer_name, error)
        return dict(layer=self.layer.layer_name, tokens=used_count, relative_l2=error, exact_cache_codes=True)


from live_fused_rope import LiveFusedRope


class C8Overlay:
    def __init__(self, model, rank, verify, pack_rows, page_size=PAGE):
        from vllm_ascend.attention import attention_v1
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        self.rank, self.pack_rows = rank, pack_rows
        self.backend, self.decode = AscendAttentionBackendImpl, AscendAttentionState.DecodeOnly
        self.states = {}
        assert page_size in (PAGE, 512)
        self.page_size = page_size
        logical_table = None
        if page_size != PAGE:
            capacity = (INPUT_TOKENS + PAGE + page_size - 1) // page_size
            logical_table = torch.arange(capacity, dtype=torch.int32, device=torch.device("npu", torch.npu.current_device())).view(1, -1)
        for module in model.modules():
            impl = getattr(module, "impl", None)
            if not isinstance(impl, self.backend) or not hasattr(module, "layer_name"):
                continue
            index = int(module.layer_name.split(".")[2])
            assert index not in self.states and not impl.enable_c8_quant
            device = torch.device("npu", torch.npu.current_device())
            state = Cache(module, device, verify and index in VERIFY_LAYERS, page_size, logical_table)
            self.states[index] = state
            impl._flagos_c8_overlay = state
        assert sorted(self.states) == list(range(LAYERS)), sorted(self.states)
        assert sha256(Path(inspect.getsourcefile(self.backend)).read_bytes()).hexdigest() == ASCEND_ATTENTION_SHA
        weak_ref = attention_v1.weak_ref_tensors

        def optional_weak_ref(value):
            return None if value is None else weak_ref(value)

        # Per-channel NZ uses symmetric quantization. Preserve absent offsets in the graph metadata.
        attention_v1.weak_ref_tensors = optional_weak_ref
        attention_v1.torch_npu = nz_fia_calls(attention_v1.torch_npu, logical_table, page_size)
        b = self.backend
        old_cache, old_params, old_graph = b.reshape_and_cache, b._get_fia_params, b.full_graph_fia

        def eligible(impl, q, meta):
            return (
                hasattr(impl, "_flagos_c8_overlay")
                and meta.attn_state == self.decode
                and q.shape == (1, Q_HEADS, DIM)
                and tuple(meta.actual_seq_lengths_q) == (1,)
                and meta.causal and impl.sliding_window is None and impl.sinks is None
                and not impl.enable_hamming_sparse
            )

        def reshape_and_cache(impl, query, key, value, kv_cache, attn_metadata, output):
            meta = attn_metadata
            if not (_EXTRA_CTX.capturing and eligible(impl, query, meta)):
                return old_cache(impl, query, key, value, kv_cache, meta, output)
            assert key.shape == value.shape == (1, HEADS, DIM)
            assert key.is_contiguous() and value.is_contiguous()
            assert not impl.is_kv_producer
            if impl.key_cache is None:
                impl.key_cache, impl.value_cache = kv_cache[0], kv_cache[1]
            slot = meta.slot_mapping[:1]
            state = impl._flagos_c8_overlay
            state.write((key, value), slot)
            if state.snapshot is not None:
                state.snapshot["k"].copy_(key)
                state.snapshot["v"].copy_(value)
                state.snapshot["slot"].copy_(slot)
            state.writer_captures += 1
            return query, key, value, output

        def get_fia_params(impl, key, value, attn_metadata, kv_cache=None):
            params = old_params(impl, key, value, attn_metadata, kv_cache)
            state = getattr(impl, "_flagos_c8_overlay", None)
            if state is not None and state.use_packed:
                if state.logical_table is not None:
                    return (*state.packed, state.page_size, state.logical_table, params[-1])
                return (*state.packed, *params[2:])
            return params

        def full_graph_fia(impl, query, key, value, attn_metadata, output, layer=None):
            meta = attn_metadata
            if not eligible(impl, query, meta):
                return old_graph(impl, query, key, value, meta, output, layer=layer)
            state = impl._flagos_c8_overlay
            assert state.writer_captures > 0 and not impl.enable_c8_quant
            if state.dense_nd is not None:
                state.attention_captures += 1
                return state.dense_nd.attend(query,output,impl.scale)
            state.use_packed = impl.enable_c8_quant = True
            try:
                result, count = old_graph(impl, query, key, value, meta, output, layer=state.layer)
            finally:
                state.use_packed = impl.enable_c8_quant = False
            if state.snapshot is not None:
                state.snapshot["q"].copy_(query)
                state.snapshot["out"].copy_(result)
            state.attention_captures += 1
            return result, count

        first = self.states[0]
        dummy = torch.zeros((1, HEADS, DIM), dtype=torch.bfloat16, device=first.packed[0].device)
        for dtype in (torch.int32, torch.int64):
            slot = torch.full((1,), -1, dtype=dtype, device=dummy.device)
            first.write((dummy, dummy), slot)
        torch.npu.synchronize()
        b.reshape_and_cache, b._get_fia_params, b.full_graph_fia = reshape_and_cache, get_fia_params, full_graph_fia
        self.prefill_installed = False
        self.early_write = False
        self.early_verify = False
        self.shared_prefill = False
        self.shared_verify = False
        self.shared_native = False
        self.early_checks = {}
        print("FLAGOS_C8_PREALLOCATED", self.rank, LAYERS, flush=True)

    def install_prefill(self):
        assert not self.prefill_installed
        self.fused_rope = LiveFusedRope(self)
        old = self.backend.forward

        def forward(impl, layer, query, key, value, kv_cache, attn_metadata, output=None,
                    output_scale=None, output_block_scale=None):
            meta = attn_metadata
            state = getattr(impl, "_flagos_c8_overlay", None)
            final_prefill = (
                state is not None and meta is not None and meta.num_prefills
                and meta.num_decodes == 0 and meta.num_actual_tokens == CHUNK
                and tuple(meta.seq_lens_list) == (INPUT_TOKENS,)
            )
            fixed_request = final_prefill and meta.num_prefills == 1 and CHUNK == INPUT_TOKENS
            early = fixed_request and self.early_write and state.calibrated
            if early:
                assert self.page_size == 512 and state.dense_nd is None
                assert state.logical_table is not None and meta.num_actual_tokens == meta.max_query_len
                if self.fused_rope.active:
                    state.fused_rope = self.fused_rope
                    state.fused_shadow = self.fused_rope.consume(state, query, key, value)
                    write_prefill((key, value), state.scales, state.packed, self.pack_rows, write_key=False)
                    if state.fused_shadow is not None:
                        self.fused_rope.check_writeback(state, query, key, value, state.fused_shadow)
                else:
                    write_prefill((key, value), state.scales, state.packed, self.pack_rows)
            if early:
                state.prefill_ready = self.shared_prefill
                state.shared_verify = self.shared_verify
                state.shared_native = self.shared_native
            try:
                result = old(impl, layer, query, key, value, kv_cache, meta, output=output,
                             output_scale=output_scale, output_block_scale=output_block_scale)
            finally:
                if early:
                    state.prefill_ready = state.shared_verify = state.shared_native = False
                    state.fused_rope = state.fused_shadow = None
            if final_prefill:
                if early:
                    state.early_writes += 1
                    index = int(layer.layer_name.split(".")[2])
                    if self.early_verify:
                        self.early_checks[str(index)] = verify_prefill(
                            state, (key, value), kv_cache, meta, self.pack_rows,
                            c8_logical_pages.pack_pages_flat, reference_codes, index in VERIFY_LAYERS,
                        )
                else:
                    state.finalize_prefill(kv_cache, meta, self.pack_rows)
            return result

        self.backend.forward = forward
        self.prefill_installed = True

    def status(self):
        return dict(rank=self.rank, layers=len(self.states), page_size=self.page_size,
                    per_rank_c8_bytes=sum(cache.nbytes for state in self.states.values() for cache in state.packed),
                    calibrated=sum(state.calibrated for state in self.states.values()),
                    conversions=[self.states[i].conversions for i in range(LAYERS)],
                    early_writes=[self.states[i].early_writes for i in range(LAYERS)],
                    early_checks=self.early_checks,
                    fused_rope=self.fused_rope.status() if self.prefill_installed else None,
                    writers=[self.states[i].writer_captures for i in range(LAYERS)],
                    reads=[self.states[i].attention_captures for i in range(LAYERS)])

    def verify(self):
        torch.npu.synchronize()
        result = [self.states[i].verify() for i in sorted(VERIFY_LAYERS)]
        return dict(rank=self.rank, checks=result)
