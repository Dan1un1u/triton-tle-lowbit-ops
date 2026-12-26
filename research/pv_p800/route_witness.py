"""Per-row witnesses on one fixed calibration prompt, never scored or timed."""
from portable_timeline_worker import PortableTimelineWorker as Parent


class WitnessWorker(Parent):
    def witness(self, mode):
        import torch
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
        if mode == "start":
            [[group]]=self.model_runner.attn_groups
            b=group.get_metadata_builder(0)
            old=b.build
            self._pages=[]
            def watch(*a,**kw):
                meta=old(*a,**kw)
                if (meta.num_prefill_tokens==8192 or len(self._pages)==4):
                    seq=int(meta.max_kv_len)
                    pages=(seq+127)//128
                    self._pages.append(meta.block_tables[0,:pages].to('cpu').tolist())
                return meta
            self._builder=(b,old)
            b.build=watch
            self._wh = handles = []
            self._wl = samples = []
            layers=[m for m in self.model_runner.model.modules() if isinstance(m,Qwen3MoeDecoderLayer)]
            assert len(layers)==48
            def hook(index,part):
                def read(m,inputs,res):
                    x=res[0] if isinstance(res,(list,tuple)) else res
                    if x is not None and x.ndim>=2 and x.shape[0]==8192:
                        # Preserve a per-row checksum and a raw sample. Avoid retaining the full input.
                        v=x.detach().reshape(8192,-1)
                        samples.append((index,part,v.sum(1,dtype=torch.float32).cpu(),
                                        v[8191].detach().cpu()))
                return read
            for i,b in enumerate(layers):
                for name,part in [("self_attn","attention"),("post_attention_layernorm","norm"),("mlp","moe")]:
                    handles.append(getattr(b,name).register_forward_hook(hook(i,part)))
            return 0
        b,old=self._builder
        b.build=old
        self._builder=None
        pages=self._pages
        assert [len(p) for p in pages]==[64,128,192,256,257], [len(p) for p in pages]
        assert all(p==pages[-1][:len(p)] for p in pages)
        assert len(set(pages[-1]))==257
        order=pages[-1]
        for h in self._wh:
            h.remove()
        self._wh=[]
        curr=self._wl
        self._wl=[]
        assert len(curr)==576,len(curr)
        if mode=="record":
            self._wref=curr
            return dict(n=len(curr),order=order)
        bad=[]
        for j,((i,p,v,s),(k,q,w,t)) in enumerate(zip(curr,self._wref,strict=True)):
            assert i==k and p==q
            if not torch.equal(v,w) or not torch.equal(s,t):
                ids=(v!=w).nonzero().flatten()
                bad.append(dict(chunk=j//144,layer=i,part=p,rows=int(ids.numel()),first=ids[:5].tolist(),
                                last_row=int((s!=t).sum()),last_row_l2=float(
                                    (s.float()-t.float()).norm()/t.float().norm().clamp_min(1e-30))))
        return dict(different=len(bad),first=bad[:8],order=order)
