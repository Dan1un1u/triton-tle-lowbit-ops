"""Diagnostic comparisons on one exact set of QKV tensors inside the engine.

Each operation is run twice on unchanged inputs. Only the first frozen
invocation advances the model. There is no timing for this instrumentation.
"""
from pathlib import Path
import torch
from backends.mthreads_s5000 import native_prefill_experiment as native
from .serving import Binding,digest
from .runtime import Workspace


class SharedBinding(Binding):
    def __init__(self):
        super().__init__()
        self.frozen=[str(Path(native.__file__).with_name(name)) for name in
                    ("w8a8-prefill-history-cached-anchor.so","w8a8-prefill-tail-shared-boundary.so")]
        assert [digest(x) for x in self.frozen]==self.cfg["original"]
        assert self.guard

    def begin(self,mode,protect):
        assert mode=="compare"
        super().begin(mode,protect)
        self.observations={}
        self.center_rows={}
        self.methods=(["mean","x4","x8","x16","x32","x64"] if getattr(self,"range_study",False)
                      else ["mean","zero","half","pow2","phase","fixed"])

    def __call__(self,q,k,v,table,seq,offsets,out,ctx,scale):
        pos=native.history_calls.get(ctx,0)
        assert self.active and self.scan and not self.matched and 0<=pos<48
        assert out.dtype==torch.bfloat16 and out.is_contiguous()
        args=(q,k,v,table,seq,offsets,ctx,scale)
        if ctx not in self.page_checks:
            ids=table[0,:ctx//64].tolist()
            assert len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<k.codes.shape[0]
            if self.page_checks:
                assert self.page_checks[ctx-8192]==ids[:(ctx-8192)//64]
            self.page_checks[ctx]=ids
        # Only this frozen call updates the model's real per-context layer index.
        assert native.prefill_paged_attention(q,k,v,table,seq,offsets,out,ctx,scale)
        assert native.history_calls[ctx]==pos+1
        norm=out.float().square().sum()
        def error(x,y):
            return (x.float()-y.float()).square().sum()
        def replay(ws,prior=None):
            tmp=torch.full_like(out,float("nan"))
            if prior is None:
                ws.run(tmp)
            else:
                ws.run(tmp,prior)
            return tmp

        # A second pass through the same two archived DSOs, not counted as
        # a second model layer. Both replays use the same dynamic pages.
        frozen=self.fp_ws(args,*self.frozen)
        assert [str(Path(lib._name)) for lib,_ in frozen.parts]==self.frozen
        frozen2=replay(frozen)
        ref_drift=error(frozen2,out)
        fp=self.fp_ws(args,"/guard-h.so","/guard-t.so")
        assert fp.parts is self.fplib
        fy=replay(fp)
        fy2=replay(fp)
        fp_err=error(fy,out)
        fp_drift=error(fy2,fy)
        if ctx==8192 or pos in self.protect:
            self.fp_used.setdefault(ctx,[]).append(pos)
            self.fp_data.setdefault(ctx,[]).append(torch.stack((fp_err,norm)))
            low_err=fp_err
            low_drift=fp_err.new_zeros(())
            quant_delta=low_drift
        else:
            assert ctx in (16384,24576,32768)
            low=Workspace(args,self.history,self.tail,self.name,self.cfg["block"],self.cfg["cols"])
            assert low.parts is self.libs
            if ctx==16384:
                assert pos not in self.centers
                self.pointers[pos]=v.codes.data_ptr()
                prior=None
            else:
                assert self.pointers[pos]==v.codes.data_ptr()
                prior=self.centers[pos]
            z=replay(low,prior)
            if ctx==16384:
                self.centers[pos]=low.meta.clone()
            z2=replay(low,prior)
            low_err=error(z,out)
            low_drift=error(z2,z)
            quant_delta=error(z,fy)
            if getattr(self,"center_study",False):
                # Keep the native library, P coding, QKV, page order and hidden
                # trajectory identical. Change only the affine V coordinates.
                assert low.e4 and low.epi
                trials=[low_err,quant_delta]
                for method in self.methods[1:]:
                    params=self.centers[pos].clone()
                    if method.startswith("x"):
                        params[512:].mul_(int(method[1:]))
                    if method=="zero":
                        params[:512].zero_()
                    if method=="half":
                        params[:512].mul_(.5)
                    if method=="pow2":
                        params[512:].copy_(torch.exp2(torch.log2(params[512:]).ceil()))
                    if method=="phase":
                        params[512:].mul_(2.**.5)
                    if method=="fixed":
                        params[512:].fill_(1./16.)
                    alt=replay(low,params)
                    trials.extend([error(alt,out),error(alt,fy)])
                self.center_rows.setdefault(ctx,[]).append(torch.stack(trials))
            self.used.setdefault(ctx,[]).append(pos)
            self.scan_data.setdefault(ctx,[]).append(torch.stack((low_err,norm)))
        self.observations.setdefault(ctx,[]).append(torch.stack(
            (norm,fp_err,low_err,ref_drift,fp_drift,low_drift,quant_delta,fy.float().square().sum())))
        # 'out' is still the frozen tensor. The alternative portions never
        # feed the next layer or write physical pages.
        return True

    def finish(self):
        r=super().finish()
        r["observations"]={}
        r["fields"]=["norm","fp_err","low_err","ref_drift","fp_drift","low_drift","quant_delta","fp_norm"]
        for ctx,rows in self.observations.items():
            values=torch.stack(rows)
            assert values.shape==(48,8) and torch.isfinite(values).all() and (values>=0).all()
            assert (values[:,[0,7]]>0).all()
            r["observations"][ctx]=values.cpu().tolist()
        assert len(r["observations"])==4
        if getattr(self,"center_study",False):
            r["v_methods"]=self.methods
            r["v_err2"]={}
            assert set(self.center_rows)=={16384,24576,32768}
            for ctx,rows in self.center_rows.items():
                z=torch.stack(rows)
                assert z.shape==(len(self.used[ctx]),12) and torch.isfinite(z).all()
                r["v_err2"][ctx]=z.cpu().tolist()
            self.center_rows.clear()
        self.observations.clear()
        return r
