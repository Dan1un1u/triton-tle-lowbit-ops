"""M109. Once-per-load Down storage, audited before either graph is used."""
import time
import torch
from ffn_shared_dw import LAYOUTS,panel,recover
from ffn_recipe import decode_layout


def pack_checked(w,mode):
    assert getattr(w,"_ffn_panel_mode",None) is None and mode in (60,61,62,63)
    result=panel(w,mode)
    assert result.is_contiguous() and result.data_ptr()!=w.data_ptr()
    assert torch.equal(recover(result,mode),w)
    result._ffn_panel_mode=mode
    return result


class Bank:
    """Keep the row layout for the exact S296 control in the same engine."""
    def __init__(self,worker,mode):
        self.mode=mode
        self.compact=False
        self.layers=[l for l in worker.model_runner.model.modules() if hasattr(l,"w2_weight")
                     and tuple(l.w2_weight.shape)==(128,2048,768)]
        assert len(self.layers)==48
        torch.cuda.synchronize()
        start=time.perf_counter()
        size=torch.cuda.memory_allocated()
        self.weights=[pack_checked(l.w2_weight,mode) for l in self.layers]
        self.keys=[l.w2_weight.data_ptr() for l in self.layers]
        torch.cuda.synchronize()
        assert len(set(self.keys+[v.data_ptr() for v in self.weights]))==96
        self.proof=dict(layers=48,mode=mode,panel=list(LAYOUTS[mode]),
                        repack_and_check_s=time.perf_counter()-start,
                        bytes=sum(w.numel() for w in self.weights),
                        extra_allocated=torch.cuda.memory_allocated()-size)
        assert self.proof["bytes"]==9*1024**3

    @torch.no_grad()
    def release_control(self):
        """The process is private and will only run packed, full 8K chunks.
        This may be called only AFTER unmeasured comparison with real row W.
        The sole Decode graph already reads the packed addresses. Never run
        this path while a control graph exists or during model warmup.
        """
        assert not self.compact and not torch.cuda.is_current_stream_capturing()
        torch.cuda.synchronize()
        size=torch.cuda.memory_allocated()
        keep=torch.cuda.memory_reserved()
        start=time.perf_counter()
        # Preserve parameter identity and metadata. No mutation of the
        # checkpoint or of the graph storage. Validate all 48 pairs first.
        for i,layer in enumerate(self.layers):
            v=self.lookup(layer.w2_weight,i)
            assert torch.equal(recover(v,self.mode),layer.w2_weight)
        for layer,new in zip(self.layers,self.weights,strict=True):
            layer.w2_weight.set_(new)
            layer.w2_weight._ffn_panel_mode=self.mode
        self.keys=[v.data_ptr() for v in self.weights]
        for i,layer in enumerate(self.layers):
            assert self.lookup(layer.w2_weight,i) is self.weights[i]
        torch.cuda.synchronize()
        freed=size-torch.cuda.memory_allocated()
        assert freed==self.proof["bytes"],(freed,self.proof["bytes"])
        self.compact=True
        return dict(bytes_released=freed,mode=self.mode,copies=1,allocated_before=size,
                    allocated_after=torch.cuda.memory_allocated(),reserved_before=keep,
                    reserved_after=torch.cuda.memory_reserved(),
                    release_and_check_s=time.perf_counter()-start)

    def lookup(self,w,layer):
        assert 0<=layer<48 and w.data_ptr()==self.keys[layer]
        assert w.dtype==torch.int8 and w.shape==(128,2048,768) and w.is_contiguous()
        alt=self.weights[layer]
        assert alt._ffn_panel_mode==self.mode
        return alt

class StreamBank(Bank):
    """Convert only worker-owned GPU tensors at the start of graph capture.

    Model construction and vLLM's initial eager warmup have finished. The
    graph will reference the original storage. The calibration controls
    still run the row-order Down, using a temporary inverse per call. No
    fallback is allowed once measurement starts. Single-slot test only.
    """
    @torch.inference_mode()
    def __init__(self,worker,mode):
        from backends.hygon_bw1000 import prefill_moe
        import tail_live
        assert not torch.cuda.is_current_stream_capturing()
        self.compact=False
        self.mode=mode
        self.layers=[l for l in worker.model_runner.model.modules() if hasattr(l,"w2_weight")
                     and tuple(l.w2_weight.shape)==(128,2048,768)]
        self.weights=[l.w2_weight for l in self.layers]
        self.keys=[w.data_ptr() for w in self.weights]
        assert len(self.keys)==len(set(self.keys))==48
        span=192*1024**2
        addrs=sorted(self.keys)
        assert all(a+span<=b for a,b in zip(addrs,addrs[1:]))
        torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        start=time.perf_counter()
        extra=[]
        for w in self.weights:
            assert w.is_cuda and w.is_contiguous() and w.dtype==torch.int8 and w.numel()==span
            assert getattr(w,"_ffn_panel_mode",None) is None
            temp=panel(w,mode)
            original=recover(temp,mode)
            assert torch.equal(original,w)
            extra.append(torch.cuda.memory_allocated()-base)
            del original
            w.copy_(temp)
            w._ffn_panel_mode=mode
            assert torch.equal(w,temp)
            del temp
        torch.cuda.synchronize()
        assert all(w.data_ptr()==a for w,a in zip(self.weights,self.keys,strict=True))
        self.proof=dict(layers=48,mode=mode,panel=list(LAYOUTS[mode]),bytes=48*span,
                        repack_and_check_s=time.perf_counter()-start,per_layer=True,
                        extra_allocated=torch.cuda.memory_allocated()-base,
                        largest_live_scratch=max(extra),pointers_unchanged=True)
        assert self.proof["extra_allocated"]==0 and max(extra)==span*2,self.proof
        self.usage=dict(prefill=0,decode=0)
        self.visits=[0]*48

        def row(w,part):
            assert not self.compact and not torch.cuda.is_current_stream_capturing()
            layer=self.keys.index(w.data_ptr())
            assert getattr(w,"_ffn_panel_mode",mode)==mode and w.shape==self.weights[layer].shape
            self.usage[part]+=1
            if part=="prefill": self.visits[layer]+=1
            return recover(w,self.mode)

        old_projection=prefill_moe._down_projection
        class RowProjection:
            def __getitem__(obj,grid):
                run=old_projection[grid]
                def checked(x,w,*args,**kwargs):
                    return run(x,row(w,"prefill"),*args,**kwargs)
                return checked

        old_tail=tail_live.launch
        def tail(func,case,kind,*args,**kwargs):
            if kind==31:
                case=(case[0],row(case[1],"decode"),*case[2:])
            else:
                assert decode_layout(kind)==mode
            return old_tail(func,case,kind,*args,**kwargs)
        prefill_moe._down_projection=RowProjection()
        tail_live.launch=tail

    def release_control(self):
        assert not self.compact and len(set(self.visits))==1 and self.visits[0]>=4,self.visits
        assert all(self.lookup(l.w2_weight,i) is self.weights[i] for i,l in enumerate(self.layers))
        self.compact=True
        return dict(mode=self.mode,copies=1,bytes_released=0,per_layer=True,
                    untimed_controls=dict(self.usage),per_layer_reads=self.visits[0],
                    allow_recover_in_timing=False)
