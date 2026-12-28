"""C280. Cross the decoder-layer boundary on complete 8K Prefill chunks only.

The packed codes and residual feed the actual QKV panel path directly.
"""
import bw1000_qkv_closed_worker as closed
import torch
from backends.hygon_bw1000 import graph_gemv as gm
from moe_next import routing, binary_id
from mix_norm import _merged_norm

shared = gm.shared
SHAPE = (8192, 2048)


class AcrossLayers:
    def __init__(self, model, mixer):
        layers = [m for m in model.modules() if hasattr(m, "input_layernorm") and
                  hasattr(getattr(m, "self_attn", None), "qkv_proj")]
        assert len(layers) == 48 and mixer.cols == 256
        assert routing._combine_routes is mixer
        self.original = mixer
        self.mode = "split"
        self.gamma = []
        self.handle = self.artifact = None
        self.residual = self.pending = None
        self.trusted = False
        for j, layer in enumerate(layers):
            if j != 47:
                post = layer.post_attention_layernorm
                post.forward = self.save(j, post.forward)
            if j:
                norm = layer.input_layernorm
                assert norm.variance_epsilon == 1.e-6 and norm._flagos_w8a8_output
                assert norm.weight.shape == (2048,) and norm.weight.dtype == torch.bfloat16
                assert norm.weight.is_contiguous()
                self.gamma.append(norm.weight)
        assert (closed.M,closed.K,closed.N,closed.PANEL,closed.TILE)==(8192,2048,5120,64,256)
        self.layers = layers
        self.base = closed.from_residual
        closed.from_residual = self.consume

    def switch(self, mode):
        assert mode in ("split", "shadow", "rowparity")
        assert mode != "rowparity" or self.trusted
        assert self.residual is self.pending is None
        self.mode = mode
        routing._combine_routes = self.original if mode == "split" else self
        return mode

    def begin(self):
        assert self.pending is self.residual is None
        self.calls = self.exits = 0
        self.errors = []

    def save(self, j, base):
        def capture(*args, **kwargs):
            result = base(*args, **kwargs)
            if self.mode != "split" and result[0].shape == SHAPE:
                assert self.pending is self.residual is None, (j,self.calls,self.pending is None)
                assert j == self.calls % 47 and len(result) == 2
                skip = result[1]
                assert skip.dtype == torch.bfloat16 and skip.shape == SHAPE and skip.is_contiguous()
                self.residual = skip
            return result
        return capture

    def __getitem__(self, grid):
        assert grid == (8192, 2)
        def call(down, prob, inverse, out, width, factor, **kw):
            assert self.pending is None and self.mode != "split"
            if self.residual is None:
                # Layer 47 hands its output to final RMSNorm, never to QKV.
                assert self.calls == (self.exits + 1) * 47
                self.exits += 1
                return self.original[grid](down, prob, inverse, out, width, factor, **kw)
            assert width == 2048 and down.shape == (65536, 2048)
            assert down.dtype == out.dtype == torch.bfloat16 and inverse is not None
            assert down.is_contiguous() and out.is_contiguous() and out.shape == SHAPE
            assert not shared._NORM_CODES
            check = self.mode == "shadow"
            if check:
                self.original[grid](down, prob, inverse, out, width, factor, **kw)
            skip = torch.empty_like(out) if check else out
            codes = torch.empty_like(out, dtype=torch.int8)
            scale = torch.empty(8192, device=out.device, dtype=torch.float32)
            j = self.calls % 47
            h = _merged_norm[(8192,)](down, prob, inverse, self.residual, self.gamma[j], skip,
                                      codes, scale, factor, 6, True, num_warps=4, num_stages=1,
                                      enable_fp_fusion=False)
            if self.handle is None:
                self.handle, self.artifact = h, binary_id(h)
            assert h is self.handle
            self.pending = (j + 1, out.data_ptr(), self.residual.data_ptr(), skip, codes, scale)
            self.residual = None
            self.calls += 1
            return h
        return call

    def consume(self, layer, positions, value, residual):
        # closed_forward calls from_residual directly for these 47 layers.
        # It bypasses the RMSNorm Python module and expects packed 256x64 panels.
        if self.mode == "split":
            return self.base(layer, positions, value, residual)
        j, value_ptr, skip_ptr, skip, codes, scale = self.pending
        self.pending = None
        assert self.layers[j] is layer and value.shape == residual.shape == SHAPE
        assert (value.data_ptr(), residual.data_ptr()) == (value_ptr, skip_ptr)
        assert not shared._NORM_CODES
        if self.mode == "shadow":
            ref_c, ref_s, ref_u = (torch.empty_like(t) for t in (codes, scale, skip))
            closed._rmsnorm_direct_panel[(8192,)](
                value, residual, self.gamma[j-1], ref_c, ref_s, ref_u, None,
                8192, 2048, 64, 1.e-6, True, ".cs", 0, 256, num_warps=4,
                enable_fp_fusion=False)
            diffs = [torch.count_nonzero(x.reshape(-1) != r.reshape(-1)) for x, r in
                     ((skip, ref_u), (codes, ref_c), (scale, ref_s))]
            self.errors.append(torch.stack(diffs))
            return self.base(layer, positions, value, residual)
        assert skip.data_ptr() == value_ptr and self.trusted
        assert not closed.prepared.VALIDATING
        return self.project(layer, positions, codes, scale, skip)

    @staticmethod
    def project(layer, positions, codes, scale, updated):
        # Continue the original packed-QKV path with its exact launch geometry.
        attn = layer.self_attn
        proj = attn.qkv_proj
        qkv = torch.empty((8192,5120), device=codes.device, dtype=torch.bfloat16)
        closed._tile_panel_gemm[(32*20,)](
            codes, proj.weight._bw1000_qkv_packed_weight, scale, proj._flagos_weight_scale,
            qkv, 8192, 5120, 2048, 256, 256, 64, 4, 5, True, True,
            num_warps=8, num_stages=2, kpack=2, enable_fp_fusion=False)
        closed.shared._count("rmsnorm_int8", 8192)
        closed.shared._count("qkv", 8192)
        for name in ("projection", *closed.prepared.FEATURES, closed.FEATURE):
            closed.pipeline._record_feature(name)
        q, k = closed.attention_runtime.normalize_and_rotate_qk(
            qkv, attn.q_norm.weight, attn.k_norm.weight, positions.view(-1),
            attn.rotary_emb.cos_sin_cache, attn.q_norm.variance_epsilon, attn.k_norm.variance_epsilon,
            encode_query=False, **closed.attention_runtime._layouts[8192])
        for _ in range(2):
            closed.shared._count("rmsnorm_heads", 8192)
        closed.pipeline._record_feature("qk_norm_rope")
        v = qkv[:, attn.q_size + attn.kv_size:]
        out, _ = attn.o_proj(attn.attn(q, k, v))
        return out, updated

    def finish(self):
        assert self.residual is self.pending is None and not shared._NORM_CODES
        split = self.mode == "split"
        assert self.calls == (0 if split else 188) and self.exits == (0 if split else 4)
        result = dict(mode=self.mode, calls=self.calls, final=self.exits, code=self.artifact)
        if self.mode == "shadow":
            assert len(self.errors) == 188
            result["changes"] = torch.stack(self.errors).sum(dim=0).tolist()
            self.trusted = result["changes"] == [0, 0, 0]
        result["verified"] = self.trusted
        return result
