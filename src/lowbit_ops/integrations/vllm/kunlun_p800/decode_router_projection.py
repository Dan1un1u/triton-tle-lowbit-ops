"""Capture the one-token BF16 expert router with its actual weight layout."""
import os


def install_router_projection(worker):
    import torch

    mode = os.environ["P800_ROUTER_MODE"]
    if mode not in {"stock", "packed", "verify"}:
        raise ValueError(mode)
    model = worker.model_runner.model
    raw = getattr(model, "runnable", model)
    layers = raw.model.layers
    assert len(layers) == 48
    worker._p800_router = {"mode": mode, "captured": [0] * len(layers),
                           "pairs": [None] * len(layers), "rows": []}

    runner = worker.model_runner
    from capture_stream_fence import install_capture_stream_fence
    install_capture_stream_fence()
    original_profile_run = runner.profile_run
    original_graph_estimate = runner.profile_cudagraph_memory

    def profile_cudagraph_memory():
        cache = runner.vllm_config.cache_config
        if cache.num_gpu_blocks_override == 260:
            estimate = 32 * 1024 * 1024
            print("P800_STATIC_CUDAGRAPH_ESTIMATE",estimate,flush=True)
            return estimate
        return original_graph_estimate()

    runner.profile_cudagraph_memory = profile_cudagraph_memory

    def profile_run(*args, **kwargs):
        cache = runner.vllm_config.cache_config
        if cache.num_gpu_blocks_override == 260:
            print("P800_STATIC_KV_MEMORY_PROFILE",cache.num_gpu_blocks_override,flush=True)
            return None
        state = worker._p800_router
        state["memory_profile_active"] = True
        method, vendor_apply = worker._p800_vendor_moe
        current_apply = method.apply
        state["memory_profile_packed_calls"] = 0
        vendor_calls = 0

        def profiled_apply(self, layer, x, *args, **kwargs):
            from backends.kunlun_p800.portable_runtime import _take_codes

            nonlocal vendor_calls
            _take_codes(x)
            vendor_calls += 1
            return vendor_apply(self, layer, x, *args, **kwargs)

        from vllm.model_executor.layers.layernorm import RMSNorm
        from backends.kunlun_p800.portable_runtime import _norm_outputs

        original_norm = RMSNorm.forward
        dummy_norm_shapes = []

        def dummy_norm(norm, x, residual=None):
            if not (getattr(norm, "_flagos_quantize", False) and x.ndim == 2
                    and x.shape[-1] == 2048 and x.dtype == torch.bfloat16):
                return original_norm(norm, x, residual)
            gamma = norm.weight
            eps = norm.variance_epsilon
            if residual is None:
                y = torch.empty_like(x)
                torch.ops._C.rms_norm(y, x, gamma, eps)
                residual_out = None
            else:
                y = x.clone()
                residual_out = residual.clone()
                torch.ops._C.fused_add_rms_norm(y, residual_out, gamma, eps)
            rows = y.float()
            scale = rows.abs().amax(dim=-1) / 127.0
            safe_scale = torch.where(scale > 0, scale, 1.0)
            codes = (rows / safe_scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            _norm_outputs[y.data_ptr()] = (codes.contiguous(), scale.contiguous())
            dummy_norm_shapes.append(int(x.shape[0]))
            return y if residual is None else (y, residual_out)

        method.apply = profiled_apply
        RMSNorm.forward = dummy_norm
        try:
            result = original_profile_run(*args, **kwargs)
            assert len(dummy_norm_shapes) == 96, dummy_norm_shapes
            assert vendor_calls == 48, vendor_calls
            return result
        finally:
            RMSNorm.forward = original_norm
            method.apply = current_apply
            state["memory_profile_active"] = False
            print("DUMMY_VENDOR_RMSNORM", len(dummy_norm_shapes),
                  sorted(set(dummy_norm_shapes)), RMSNorm.forward is original_norm, flush=True)
            print("MEMORY_PROFILER_VENDOR_MOE_CALLS", vendor_calls, flush=True)

    runner.profile_run = profile_run

    def bind_gate(gate, index):
        method = gate.quant_method
        stock = method.apply
        weight = gate.weight
        assert weight.dtype == torch.bfloat16 and tuple(weight.shape) == (128, 2048)
        packed = None
        if mode != "stock":
            host = weight.detach().cpu()
            packed_host = host.transpose(0,1).contiguous()
            packed = packed_host.to(weight.device,non_blocking=False)
            if index in (0,47):
                actual = packed.cpu().view(torch.int16)
                assert torch.equal(actual,packed_host.view(torch.int16)), index
                print("P800_CPU_ROUTER_PACK_VERIFIED",index,flush=True)
            if index % 8 == 7:
                from startup_device_fences import fence
                fence(f"packed_router_{index}")
        state = worker._p800_router

        def dispatch(layer, x, bias=None):
            if (state.get("memory_profile_active") and layer is gate and packed is not None
                    and x.ndim==2 and x.shape[1]==2048 and x.dtype==torch.bfloat16 and bias is None):
                state["memory_profile_packed_calls"] += 1
                return torch.mm(x, packed)
            if layer is not gate or tuple(x.shape) != (1, 2048) or not torch.cuda.is_current_stream_capturing():
                return stock(layer, x, bias)
            if bias is not None or x.dtype != torch.bfloat16:
                raise RuntimeError("Unexpected BF16 router contract on one-token capture")
            state["captured"][index] += 1
            if mode == "stock":
                return stock(layer, x, bias)
            candidate = torch.mm(x, packed)
            if mode == "verify":
                reference = stock(layer, x, bias)
                state["pairs"][index] = (reference.detach(), candidate.detach())
            return candidate

        method.apply = dispatch

    for index, layer in enumerate(layers):
        bind_gate(layer.mlp.gate, index)


def collect_router_step(worker):
    import torch

    state = worker._p800_router
    pairs = state["pairs"]
    if not all(pair is not None for pair in pairs):
        raise RuntimeError("Missing one-token router graph buffers")
    values = torch.cat([tensor for pair in pairs for tensor in pair], dim=0)
    state["rows"].append(values.cpu().reshape(48, 2, 128))


def validate_router(worker):
    import torch

    state = worker._p800_router
    calls = state["captured"]
    if len(set(calls)) != 1 or min(calls) <= 0:
        raise RuntimeError(f"Inconsistent one-token graph capture across the 48 routers: {calls}")
    output = {"mode": state["mode"], "graph_layers": len(calls), "captures_per_layer": calls[0]}
    if state["mode"] == "verify":
        if len(state["rows"]) != 127:
            raise RuntimeError(f"Incomplete live router verification ({len(state['rows'])} steps)")
        signals = torch.stack(state["rows"]).float()
        old, new = signals[:, :, 0], signals[:, :, 1]
        l2 = torch.linalg.vector_norm(old - new, dim=-1) / torch.linalg.vector_norm(old, dim=-1).clamp_min(1e-30)
        old_order = old.topk(8, dim=-1).indices
        new_order = new.topk(8, dim=-1).indices
        top8 = torch.eq(old_order, new_order).all(dim=-1)
        experts = old_order.sort(dim=-1).values
        same_experts = (experts == new_order.sort(dim=-1).values).all(dim=-1)
        old_weights = torch.softmax(old.gather(-1, experts), dim=-1)
        new_weights = torch.softmax(new.gather(-1, experts), dim=-1)
        weights_l2 = (torch.linalg.vector_norm(old_weights - new_weights, dim=-1)
                      / torch.linalg.vector_norm(old_weights, dim=-1).clamp_min(1e-30))
        order_changes = []
        for step, layer in (~top8).nonzero().tolist():
            order_changes.append({"step": step + 1, "layer": layer,
                                  "old_ids": old_order[step, layer].tolist(),
                                  "new_ids": new_order[step, layer].tolist(),
                                  "old_logits": old[step, layer].gather(0, experts[step, layer]).tolist(),
                                  "new_logits": new[step, layer].gather(0, experts[step, layer]).tolist()})
        output.update(checked_steps=127, router_rows=int(l2.numel()), max_relative_l2=float(l2.max()),
                      max_same_expert_weight_l2=float(weights_l2.max()),
                      bitwise_equal_rows=int(old.eq(new).all(dim=-1).sum()),
                      ordered_top8_equal_rows=int(top8.sum()),
                      top8_set_equal_rows=int(same_experts.sum()), order_changes=order_changes)
        if not bool((l2 < .01).all() and (weights_l2 < .01).all() and same_experts.all()):
            raise RuntimeError(f"Router verification failed: {output}")
    return output

