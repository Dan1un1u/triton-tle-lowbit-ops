"""Edit here. Candidates must provide per-layer coverage and evidence of execution."""
from __future__ import annotations


class Baseline:
    def dispatch(self, layer, original, x, ids, kwargs):
        return original(x, ids, row_idx_type=1, **kwargs)

    def gate(self, layer, pipeline, *args):
        return pipeline.run(*args)

    def down(self, layer, original, kind, args):
        return original(kind, *args)

    def reduce(self, layer, original, x):
        return original(x)

    def finish(self):
        return dict(algorithm="orbit-bound-zw")


class Dispatch(Baseline):
    def __init__(self, choice, probe, plan):
        import moe_bins
        import moe_dispatch
        from hashlib import sha256
        from pathlib import Path
        for mod in (moe_bins, moe_dispatch):
            p = Path(mod.__file__).resolve()
            assert p.parent == Path(__file__).resolve().parent
            assert sha256(p.read_bytes()).hexdigest() == plan["staged"][p.name]
        self.plan = plan
        self.choice = choice
        self.probe = probe
        self.coverage = []
        self.verified = []
        self.consumed = []
        self.prefix = None
        self.restore_prefix = None
        self.router_layers = []
        self.router_verified = []
        self.restore_selector = None
        self.direct = choice in ("direct","route16")
        self.histogram = plan.get("prefix","counts")
        self.fold=False
        self.hist=None
        if self.direct:
            self.use_prefix()
        if choice == "route16":
            self.use_router()

    def use_router(self):
        import torch
        import moe_router
        from hashlib import sha256
        from pathlib import Path
        from vllm_ascend.device.device_op import DeviceOperator
        path = Path(moe_router.__file__).resolve()
        assert path.parent == Path(__file__).resolve().parent
        assert sha256(path.read_bytes()).hexdigest() == self.plan["staged"][path.name]
        original = DeviceOperator.moe_gating_top_k
        def route(x, **kw):
            if x.shape != (32768,128) or x.dtype != torch.bfloat16:
                return original(x,**kw)
            assert kw["k"]==8 and kw["renorm"]==1 and kw["norm_type"]==0 and not kw["out_flag"]
            assert kw.get("bias_opt") is None and kw.get("routed_scaling_factor",1.)==1.
            assert kw.get("eps",1.e-20)==1.e-20 and kw.get("group_count") in (1,None)
            assert kw.get("k_group") in (1,None)
            p,i=moe_router.select("fast",x)
            pos = len(self.coverage)
            self.router_layers.append(pos)
            if self.probe=="audit":
                p0,i0,_=original(x,**kw)
                assert p.dtype==p0.dtype and i.dtype==i0.dtype
                if not torch.equal(i,i0) or not torch.equal(p.view(torch.int16),p0.view(torch.int16)):
                    raise ValueError(f"topk mismatch layer {pos} ids={(i!=i0).sum().item()} weights={(p!=p0).sum().item()}")
                self.router_verified.append(pos)
            # Third output is explicitly disabled in the audited call.
            return p,i,None
        self.restore_selector = DeviceOperator, original
        DeviceOperator.moe_gating_top_k = staticmethod(route)

    def use_prefix(self):
        # Limit the bypass to *this request*, 1->0, and the same counts buffer.
        # Keep the tensor alive across the hook so its address cannot get reused.
        from vllm_ascend.ops.fused_moe import moe_mlp
        original = moe_mlp.cumsum_group_list
        self.restore_prefix = original

        def prefix(group_list, src_list_type, dst_list_type, active_num=0, expert_num=0):
            if self.prefix is not None and (src_list_type, dst_list_type) == (1, 0):
                layer, counts, ends = self.prefix
                if (group_list.data_ptr() == counts.data_ptr()
                        and group_list.dtype == counts.dtype and group_list.shape == counts.shape
                        and group_list.is_contiguous() and group_list.device == counts.device):
                    if self.probe == "audit":
                        import torch
                        assert torch.equal(ends, original(group_list, 1, 0))
                    self.consumed.append(layer)
                    self.prefix = None
                    return ends
            return original(group_list, src_list_type, dst_list_type, active_num, expert_num)
        moe_mlp.cumsum_group_list = prefix

    def dispatch(self, layer, original, x, ids, kwargs):
        from moe_dispatch import dispatch
        assert kwargs["active_num"] == ids.numel() == 262144
        assert list(kwargs["active_expert_range"]) == [0, 128]
        assert kwargs["expert_tokens_num_type"] == 1 and kwargs["expert_tokens_num_flag"]
        if self.direct:
            from moe_bins import direct
            assert kwargs["quant_mode"] == 1 and kwargs["scale"] is None and kwargs["expert_num"] == 128
            parts = direct(x, ids, prefix=self.histogram, verify=self.probe=="audit",
                           with_hist=self.fold)
            if self.fold:
                assert self.hist is None
                self.hist=(layer,parts[1],parts[5])
            result = parts[:4]
            self.prefix = (layer, parts[2], parts[4])
        else:
            result = dispatch(self.choice, original, x, ids, kwargs)
        self.coverage.append(layer)
        if self.probe == "audit":
            import torch
            control = original(x, ids, row_idx_type=1, **kwargs)
            for i, (u, v) in enumerate(zip(result, control)):
                assert u.shape == v.shape and u.dtype == v.dtype
                if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                    raise RuntimeError(f"layer {layer} dispatch field {i} changed")
            self.verified.append(layer)
        return result

    def finish(self):
        import moe_bins
        if self.restore_selector is not None:
            cls, original = self.restore_selector
            cls.moe_gating_top_k = staticmethod(original)
            assert self.router_layers == self.coverage, self.router_layers
        if self.restore_prefix is not None:
            from vllm_ascend.ops.fused_moe import moe_mlp
            moe_mlp.cumsum_group_list = self.restore_prefix
            assert self.consumed == self.coverage, self.consumed
        assert self.hist is None
        assert self.coverage == list(range(48))
        active = {symbol: digest for (obj, symbol, blocks), (kernel,digest)
                  in moe_bins.CACHE.items() if obj+".o" in self.plan["objects"]}
        assert active and set(active.values()) <= set(self.plan["objects"].values())
        if self.choice == "bins-tle":
            assert moe_bins.SCALE_PIN
        elif self.direct:
            selected = ["moe_direct_dispatch","moe_prefix_"+self.histogram]
            if self.restore_selector is not None:
                selected.append("moe_topk_fast")
            active = {k:active[k] for k in selected}
        return dict(algorithm=self.choice, coverage=self.coverage, exact=self.verified, objects=active,
                    ends_reused=self.consumed, topk=self.router_layers, topk_verified=self.router_verified,
                    histogram=self.histogram, row_scale=moe_bins.SCALE_PIN, additional_weights=0)


def make(choice, rank, probe, plan):
    if choice == "base":
        return Baseline()
    if choice in ("bins-tle", "direct", "route16"):
        return Dispatch(choice, probe, plan)
    raise ValueError(f"unrecognized candidate {choice}")
