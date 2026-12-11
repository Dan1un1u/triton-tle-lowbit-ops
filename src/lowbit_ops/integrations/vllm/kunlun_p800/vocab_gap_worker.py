"""Opt-in P800 one-row BF16 vocabulary projection A/B."""
class VocabGapMixin:
    def install_p800_vocab_layout(self):
        import torch
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        runner = self.model_runner
        wrapper = runner.model
        if not isinstance(wrapper, CUDAGraphWrapper) or runner.model_config.hf_config.model_type != "qwen3_moe":
            raise RuntimeError("Expected the frozen Qwen3 MoE Decode graph")
        head = wrapper.runnable.lm_head
        method = head.quant_method
        weight = head.weight
        if type(method).__name__ != "UnquantizedEmbeddingMethod" or weight.dtype != torch.bfloat16:
            raise RuntimeError("Expected the stock BF16 vocabulary projection")
        if tuple(weight.shape) != (151936, 2048):
            raise RuntimeError(f"Unexpected vocabulary projection shape {tuple(weight.shape)}")
        packed = weight.detach().t().contiguous()
        torch.cuda.synchronize()
        stock_apply = method.apply
        state = {"mode": "stock", "hits": 0, "pairs": []}

        def apply(layer, x, bias=None):
            if layer is not head or not getattr(self, "_p800_vocab_decode_step", False):
                return stock_apply(layer, x, bias)
            if bias is not None or tuple(x.shape) != (1, 2048) or x.dtype != torch.bfloat16:
                raise RuntimeError("Unexpected single-token BF16 vocabulary projection call")
            state["hits"] += 1
            if state["mode"] == "stock":
                return stock_apply(layer, x, bias)
            result = torch.mm(x, packed)
            if state["mode"] == "validation":
                expected = stock_apply(layer, x, bias)
                state["pairs"].append((x.detach().clone(), expected.detach(), result.detach()))
            return result

        method.apply = apply
        self._p800_vocab_state = state
        self._p800_vocab_weight = weight
        return self.rank

    def set_p800_vocab_layout(self, mode):
        if mode not in {"stock", "packed", "validation"}:
            raise ValueError(mode)
        self._p800_vocab_state.update(mode=mode, hits=0, pairs=[])
        return self.rank

    def read_p800_vocab_layout(self, expected_calls):
        state = self._p800_vocab_state
        if state["hits"] != expected_calls:
            raise RuntimeError(f"Expected {expected_calls} vocabulary calls, got {state['hits']}")
        info = {"mode": state["mode"], "calls": state["hits"]}
        if state["mode"] != "validation":
            return info

        import torch

        rows, controls, candidates = zip(*state["pairs"], strict=True)
        if len(rows) != expected_calls:
            raise RuntimeError(f"Expected {expected_calls} real logits rows, got {len(rows)}")
        actual = torch.cat(candidates).cpu().float()
        reference = torch.cat(controls).cpu().float()
        differences = torch.linalg.vector_norm(actual - reference, dim=1)
        l2 = differences / torch.linalg.vector_norm(reference, dim=1).clamp_min(1e-30)
        agreement = int((actual.argmax(dim=1) == reference.argmax(dim=1)).sum())
        # Independently recompute a strided sample of every logits row on CPU.
        stride = 31
        sampled = self._p800_vocab_weight.detach()[::stride].contiguous().cpu()
        cpu_reference = torch.nn.functional.linear(torch.cat(rows).cpu().float(), sampled.float()).bfloat16().float()
        cpu_l2 = (torch.linalg.vector_norm(actual[:, ::stride] - cpu_reference, dim=1)
                  / torch.linalg.vector_norm(cpu_reference, dim=1).clamp_min(1e-30))
        if not bool((l2 < .01).all() and (cpu_l2 < .01).all()) or agreement != expected_calls:
            raise RuntimeError(f"Vocabulary validation failed: L2={l2.max().item()}, CPU L2={cpu_l2.max().item()}, top1={agreement}")
        info.update(pytorch_max_relative_l2=float(l2.max()), pytorch_median_relative_l2=float(l2.median()),
                    cpu_sampled_max_relative_l2=float(cpu_l2.max()), cpu_channels=int(sampled.shape[0]),
                    natural_top1_agreement=agreement, bitwise_equal_rows=int((actual == reference).all(1).sum()))
        state["pairs"].clear()
        return info

