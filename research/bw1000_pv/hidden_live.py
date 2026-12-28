"""D259. Exact Decode residual plus INT8 QKV, separate from the norm-router study.
The activation object is a checked handle to a deferred row only during
capture. The input and the output matrices of all other layers are untouched.
"""
import torch
from mv_live import PageWorker as Parent, PageAudit as ParentAudit
from backends.hygon_bw1000 import graph_gemv as gm
from norm_qkv import run

shared=gm.shared
MODE=(16,True,256)


class Bridge:
    def __init__(self,model,shadow):
        self.shadow=shadow
        self.info={}
        self.pending=None
        self.order=[]
        layers=[m for m in model.modules() if hasattr(m,"input_layernorm") and
                hasattr(getattr(m,"self_attn",None),"qkv_proj")]
        assert len(layers)==48
        if shadow:
            self.pos=torch.zeros(1,device="cuda",dtype=torch.int64)
            self.steps=torch.zeros_like(self.pos)
            self.log=torch.empty((47*127,6),device="cuda",dtype=torch.float32)
        for j,layer in enumerate(layers):
            if j==0:
                continue
            norm=layer.input_layernorm
            assert norm.variance_epsilon==1.e-6 and norm.weight.is_contiguous()
            assert norm.weight.dtype==torch.bfloat16 and norm._flagos_w8a8_output
            norm.forward=self.entrance(j,norm,norm.forward,layer.self_attn.qkv_proj)
        proj=layers[1].self_attn.qkv_proj
        x=torch.zeros((1,2048),device="cuda",dtype=torch.bfloat16)
        sample=(x,x.clone(),layers[1].input_layernorm.weight,proj.weight,proj._flagos_weight_scale,{})
        run(sample,MODE,info=self.info)
        if shadow:
            run(sample,MODE,True)
        gm.pipeline._scaled_int8_gemm=self.project(gm.pipeline._scaled_int8_gemm)

    def entrance(self,j,norm,base,proj):
        def capture(value,residual=None):
            if not (shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()):
                return base(value,residual)
            assert self.pending is None and j==len(self.order)+1
            assert value.shape==residual.shape==(1,2048)
            assert value.dtype==residual.dtype==torch.bfloat16
            assert value.is_contiguous() and residual.is_contiguous()
            if self.shadow:
                result=base(value,residual)
                updated=result[1]
            else:
                assert value.data_ptr() not in shared._NORM_CODES
                shared._NORM_CODES[value.data_ptr()]=(value,None)
                shared._count("rmsnorm_int8",1)
                updated=torch.empty_like(value)
                result=value,updated
            self.pending=(j,value,residual,norm.weight,updated,proj.weight.data_ptr())
            return result
        return capture

    def project(self,base):
        def capture(x,w,xs,ws,*,output_dtype,out=None):
            if self.pending is None:
                return base(x,w,xs,ws,output_dtype=output_dtype,out=out)
            j,h,r,g,updated,ptr=self.pending
            assert shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()
            assert w.data_ptr()==ptr and w.shape==(5120,2048) and w.dtype==torch.int8
            assert output_dtype==torch.bfloat16 and ws.numel()==5120
            assert w.is_contiguous() and ws.is_contiguous()
            case=(h,r,g,w,ws,{})
            self.pending=None
            self.order.append(j)
            info={}
            if self.shadow:
                ref=base(x,w,xs,ws,output_dtype=output_dtype,out=out)
                pred,res=run(case,MODE,info=info)
                checked,copy,c,s=run(case,MODE,True)
                errors=torch.stack([(a!=b).sum().float() for a,b in (
                    (pred,ref),(res,updated),(checked,ref),(copy,updated),(c,x),(s,xs.view(1)))])
                self.log.index_copy_(0,self.pos,errors[None,:])
                self.pos.add_(1).remainder_(47*127)
                self.steps.add_(1)
                y=ref
            else:
                assert x is h and xs is None
                if out is not None:
                    assert out.shape==(1,5120) and out.is_contiguous() and out.dtype==output_dtype
                y,_=run(case,MODE,info=info,out_buffer=out,res_buffer=updated)
                gm._count("qkv_gemv")
            assert self.info==info
            return y
        return capture

    def begin(self):
        assert self.order==list(range(1,48)) and self.pending is None
        if self.shadow:
            self.pos.zero_()
            self.steps.zero_()

    def summary(self):
        return dict(shadow=self.shadow,compiled=self.info,layers=self.order,mode=list(MODE))

    def proof(self):
        assert self.shadow and self.pos.item()==0 and self.steps.item()==47*127
        c=self.log.sum(0).to(torch.int64).tolist()
        return dict(**self.summary(),rows=self.steps.item(),verified=not any(c),changes=c,
                    different_rows=int((self.log>0).any(1).sum()),
                    different_by_layer=(self.log>0).any(1).view(127,47).sum(0).tolist())


class PageWorker(Parent):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        self._hidden=Bridge(self.model_runner.model,self._projections.shadow)
        return result


class PageAudit(ParentAudit):
    def begin_native_request(self):
        self._hidden.begin()
        return super().begin_native_request()

    def finish_native_request(self):
        rec=super().finish_native_request()
        rec["hidden_qkv"]=self._hidden.summary()
        return rec

    def audit_hidden_qkv(self):
        return self._hidden.proof()
