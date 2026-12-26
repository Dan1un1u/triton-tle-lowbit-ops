"""Private fixed-workload layer witnesses. Never use these runs for timing."""
from pathlib import Path


def trace_layers(self,tag,enable):
    import torch
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    if not enable:
        for handle in self._pv_handles:
            handle.remove()
        assert len(self._pv_drift["0/block/0"])==4
        torch.save(self._pv_drift,Path("/probe")/("drift-"+tag+".pt"))
        count=len(self._pv_drift)
        self._pv_drift={}
        return count
    self._pv_drift=data={}
    self._pv_handles=handles=[]
    layers=[m for m in self.model_runner.model.modules() if isinstance(m,Qwen3MoeDecoderLayer)]
    assert len(layers)==48
    ids=torch.tensor([0,1,256,4063,8188,8191],device=self.model_runner.device,dtype=torch.int64)
    def make_hook(name):
        def observe(module,inputs,outputs):
            for i,v in enumerate(outputs if isinstance(outputs,(list,tuple)) else [outputs]):
                if isinstance(v,torch.Tensor) and v.ndim>=2 and v.size(0)==8192:
                    samples=v.index_select(0,ids).detach().cpu()
                    data.setdefault(f"{name}/{i}",[]).append(samples)
        return observe
    for i,block in enumerate(layers):
        names={"":"block", "self_attn":"attn", "mlp":"moe",
               "input_layernorm":"pre", "post_attention_layernorm":"post",
               "self_attn.qkv_proj":"qkv","self_attn.q_norm":"qn",
               "self_attn.k_norm":"kn","self_attn.attn":"context","self_attn.o_proj":"out",
               "mlp.gate":"router"}
        for k,m in block.named_modules():
            if k in names:
                handles.append(m.register_forward_hook(make_hook(f"{i}/{names[k]}")))
    return 0
