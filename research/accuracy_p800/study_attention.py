"""Accuracy-only counterfactuals. Never compare the time of a shadow pass to a single pass."""
from collections import Counter
from pathlib import Path
import json

import torch
from backends.kunlun_p800 import portable_runtime as runtime
from p800_chunk_profile_worker import PackedDecodeWorker


def vendor_attention(worker, arm):
    """C overwrites both phases. P overwrites just prefill with vendor BF16."""
    from vllm_xpu.v1.attention.backends.kunlun_attention import KunlunAttentionImpl

    native = KunlunAttentionImpl.forward
    production = runtime._attention
    assert native is not production
    caches = {}
    current = []
    if arm in ("V", "Q"):
        import compact_live
        live = compact_live.run_tail

        def unpack(q, k, v, qs, ks, out, *args, **kwargs):
            if worker._stable_enabled:
                assert not current and q.dtype == k.dtype == torch.int8 and v.dtype == torch.bfloat16
                # Counterfactuals use vendor floating QK. V uses the actual
                # read-back V, Q additionally exposes quantization of Q and K.
                size = q.size(1)
                assert size == 8192
                vv = v[:, -size:].transpose(0,1).contiguous()
                if arm == "Q":
                    q0 = (q.float() * qs[..., None]).transpose(0,1).contiguous()
                    k0 = (k[:, -size:].float() * ks[:, -size:, None]).transpose(0,1).contiguous().bfloat16()
                else:
                    q0 = k0 = None
                current.append((q0, k0, vv))
            return live(q, k, v, qs, ks, out, *args, **kwargs)

        compact_live.run_tail = unpack

    def double(self, layer, query, key, value, kv_cache, attn_metadata,
               k_scale=1.0, v_scale=1.0, output=None, output_scale=None, output_block_scale=None):
        # Keep the original graph, counters, quantized KV and guards alive.
        shape_args = self, layer, query, key, value
        extra = output_scale, output_block_scale
        out = production(*shape_args, kv_cache, attn_metadata, k_scale, v_scale, output, *extra)
        if attn_metadata is None:
            return out
        is_decode = attn_metadata.num_prefill_tokens == 0
        if is_decode and arm not in ("C","M","N"):
            return out
        assert kv_cache.shape[0] == 2 and query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert not any(v is not None for v in extra)
        n = int(kv_cache.shape[1])
        if layer not in caches or caches[layer].size(1) != n:
            caches[layer] = torch.empty((2, n, 4, 128, 128), dtype=torch.bfloat16, device=query.device)
        if is_decode:
            if torch.cuda.is_current_stream_capturing():
                worker._capture_layers.add(layer.layer_name)
        else:
            worker._replace_counts[int(attn_metadata.max_kv_len)] += 1
        if worker._stable_enabled and arm in ("V", "Q"):
            q0, k0, vv = current.pop()
            assert not is_decode and vv.shape == (8192, 4, 128)
            if arm == "Q":
                query = (q0 / float(self.scale)).bfloat16().view_as(query)
                key = k0.view_as(key)
            shape_args = self, layer, query, key, vv.view_as(value)
        dest = output if output is not None else out.view(-1, 32, 128)
        result = native(*shape_args, caches[layer], attn_metadata, k_scale, v_scale, dest, *extra)
        assert result.data_ptr() == out.data_ptr()
        return result

    runtime._attention = double


def upstream_controls(worker, arm):
    """N uses vendor W8A8 expert and linear operations. M restores only experts.

    Keep both snapshots of the loader scales. The vendor and our functions
    consume distinct, verified units. Calls on the overwritten outputs do not
    count as timing samples.
    """
    from vllm_xpu.model_executor.layers.quantization.compressed_tensors_moe import (
        KunlunCompressedTensorsW8A8Int8MoEMethod as NativeExpert,
    )
    from vllm_xpu.model_executor.layers.quantization.kernels.scaled_mm.cutlass import (
        KunlunCutlassScaledMMLinearKernel as NativeLinear,
    )
    vendor_moe, custom_moe = NativeExpert.apply, runtime._moe
    vendor_dense, custom_dense = NativeLinear.apply_weights, runtime._dense
    assert vendor_moe is not custom_moe and vendor_dense is not custom_dense
    worker._shadow_prefill = Counter()
    worker._shadow_graph = set()

    def mark(op, layer, x):
        if x.shape[0] == 8192:
            worker._shadow_prefill[op] += 1
        elif x.shape[0] == 1 and torch.cuda.is_current_stream_capturing():
            worker._shadow_graph.add((op, id(layer)))

    def experts(self, layer, x, topk_weights, topk_ids, shared_experts_input=None):
        assert shared_experts_input is None
        old = custom_moe(self,layer,x,topk_weights,topk_ids,shared_experts_input)
        result = vendor_moe(self,layer,x.clone(),topk_weights,topk_ids,None)
        assert result.shape==old.shape and result.dtype==old.dtype
        mark("expert",layer,x)
        return result

    def dense(self,layer,x,bias=None):
        old = custom_dense(self,layer,x,bias)
        result = vendor_dense(self,layer,x,bias)
        assert result.shape==old.shape and result.dtype==old.dtype
        mark("qkv" if layer.prefix.endswith(".qkv_proj") else "o",layer,x)
        return result

    runtime._moe = experts
    if arm=="N":
        runtime._dense = dense


def stable_attention(worker):
    # Same gathered INT8 Q, K and stored KV, actual QK integer dot. The score
    # scaling ABI is 1/160000 in the XPU Triton backend. The stable reference
    # explicitly reverses it. A diagnostic check is required before use.
    import compact_live
    from stable_full import build

    original = compact_live.run_tail
    plan = [(first, tuple(range(32))) for first in range(0, 8192, 512)]

    def replace(q, k, v, qs, ks, out, *args, **kw):
        flags, fallback = original(q, k, v, qs, ks, out, *args, **kw)
        if not worker._stable_enabled:
            return flags, fallback
        ctx = k.size(1)
        assert q.shape == (32, 8192, 128) and k.shape == v.shape == (4, ctx, 128)
        assert q.dtype == k.dtype == torch.int8 and v.dtype == torch.bfloat16
        assert qs.shape == (32, 8192) and ks.shape == (4, ctx)
        # All query rows are recomputed. No fast output or repair is retained.
        values = v.half().contiguous()
        build(q, k, values, qs.contiguous(), ks.contiguous(), 128, 256, 512, plan, out)()
        if ctx not in worker._stable_checks:
            worker._stable_checks[ctx] = verify_stable(q, k, values, qs, ks, out)
        worker._replace_counts[ctx] += 1
        return flags, fallback

    compact_live.run_tail = replace


def verify_stable(q, k, v, qs, ks, out):
    """A few rows per head including causal boundaries, compared to integer CPU dots."""
    ctx = k.size(1)
    ids = torch.tensor([0, 1, 127, 128, 255, 256, 511, 512, 2047, 4096, 8064, 8191])
    gpu_ids = ids.to(q.device)
    cpu_q = q.index_select(1, gpu_ids).cpu().int()
    sq = qs.index_select(1, gpu_ids).cpu().float()
    sk = ks.cpu().float()
    oc = out.index_select(0, gpu_ids).transpose(0, 1).cpu().float()
    vc, kc = v.cpu().float(), k.cpu()
    err = []
    for h in range(4):
        section = slice(h*8, h*8+8)
        score = (cpu_q[section].reshape(-1, 128) @ kc[h].int().T.contiguous()).float()
        score = score * sq[section].reshape(-1, 1) * sk[h]
        visible = torch.arange(ctx)[None, :] <= ids.repeat(8)[:, None] + ctx - 8192
        score.masked_fill_(~visible, -1e20)
        s = score.reshape(len(score), -1, 256)
        peak = s.amax(-1)
        p = (s - peak[..., None]).exp() * visible.view_as(s)
        weight = (peak - peak.amax(-1, keepdim=True)).exp()
        part = torch.einsum("rsk,skd->rsd", p.half().float(), vc[h].view(-1, 256, 128))
        ref = (part * weight[..., None]).sum(1) / (p.sum(2)*weight).sum(1, keepdim=True)
        actual = oc[section].reshape_as(ref)
        err.append(float((ref.bfloat16().float()-actual).norm()/ref.norm()))
    print("STABLE_CHECK", ctx, err, flush=True)
    assert max(err) < .01 and torch.isfinite(oc).all()
    return err


class CounterfactualWorker(PackedDecodeWorker):
    def load_model(self, *args, **kwargs):
        arm = json.loads(Path("/probe/study.json").read_bytes())["arms"]
        self._replace_counts = Counter()
        self._capture_layers = set()
        self._stable_enabled = False
        self._stable_checks = {}
        if arm in ("C", "M", "N", "P", "V", "Q"):
            vendor_attention(self, arm)
            if arm in ("M","N"):
                upstream_controls(self, arm)
        elif arm == "D":
            stable_attention(self)
        else:
            raise ValueError(arm)
        return super().load_model(*args, **kwargs)
