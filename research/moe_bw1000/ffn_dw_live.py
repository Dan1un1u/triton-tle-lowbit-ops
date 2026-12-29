"""M109. Once-per-load Down storage, audited before either graph is used."""
import time
import torch
from ffn_shared_dw import LAYOUTS,panel,recover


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
