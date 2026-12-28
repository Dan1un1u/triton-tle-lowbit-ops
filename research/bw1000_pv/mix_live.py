"""C280. Cross the decoder-layer boundary on complete 8K Prefill chunks only.

The consumed activation is the norm's encoded row. The regular return tensor
is a handle to that exact pair, consumed by the QKV projection. No reader
outside this audited, single-request path is allowed to see the handle.
"""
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
                norm.forward = self.consume(j, norm.forward)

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
                assert self.pending is self.residual is None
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
                                      codes, scale, factor, 6, num_warps=4, num_stages=1,
                                      enable_fp_fusion=False)
            if self.handle is None:
                self.handle, self.artifact = h, binary_id(h)
            assert h is self.handle
            self.pending = (j + 1, out.data_ptr(), self.residual.data_ptr(), skip, codes, scale)
            self.residual = None
            self.calls += 1
            return h
        return call

    def consume(self, j, base):
        def enter(value, residual=None):
            if self.mode == "split" or value.shape != SHAPE:
                return base(value, residual)
            layer, value_ptr, skip_ptr, skip, codes, scale = self.pending
            self.pending = None
            assert layer == j and (value.data_ptr(), residual.data_ptr()) == (value_ptr, skip_ptr)
            assert not shared._NORM_CODES
            if self.mode == "shadow":
                y, u = base(value, residual)
                c, s = shared._NORM_CODES[y.data_ptr()]
                diffs = [torch.count_nonzero(x.reshape(-1) != r.reshape(-1)) for x, r in
                         ((skip, u), (codes, c), (scale, s))]
                self.errors.append(torch.stack(diffs))
                return y, u
            assert skip.data_ptr() == value_ptr and self.trusted
            shared._NORM_CODES[value_ptr] = (codes, scale)
            shared._count("rmsnorm_int8", SHAPE[0])
            return value, skip
        return enter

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
