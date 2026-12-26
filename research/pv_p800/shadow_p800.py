"""Diagnostic-only counterfactual on actual model activations; never a timing arm.

After each long production Attention, replay both actual launches on the same
inputs, at zero integer PV exposure. The live output is never a destination of
the second pass. Use the same arithmetic, packing, guards and repairs. Export
only energy, call counts and routing evidence. Do not retain per-token values.
"""
import hashlib
import inspect
from pathlib import Path

import torch
import triton
import triton.language as tl
from portable_timeline_worker import PortableTimelineWorker


@triton.jit
def _energy(Observed, Reference, Part, Size:tl.constexpr):
    block=tl.program_id(0)
    offs=block*Size+tl.arange(0,Size)
    x=tl.load(Observed+offs).to(tl.float32)
    y=tl.load(Reference+offs).to(tl.float32)
    delta=x-y
    tl.store(Part+2*block, tl.sum(delta*delta,0))
    tl.store(Part+2*block+1, tl.sum(y*y,0))


def energy(out,ref,audit):
    assert out.dtype==ref.dtype==torch.bfloat16 and ref.shape==out.shape
    assert out.is_contiguous() and ref.is_contiguous() and out.numel()==33554432
    n=out.numel()//2048
    buf=torch.empty((n,2),dtype=torch.float32,device=out.device)
    buf.fill_(float("nan"))
    _energy[(n,)](out,ref,buf,2048,enable_fp_fusion=False)
    m=buf.cpu().double()
    assert torch.isfinite(m).all() and (m>=0).all()
    sums=m.sum(0)
    if audit:
        x=out.cpu().float()
        y=ref.cpu().float()
        z=torch.stack(((x-y).square().sum(dtype=torch.float64),y.square().sum(dtype=torch.float64)))
        assert torch.allclose(z,sums,rtol=3e-5,atol=1.e-18),(z,sums)
    assert float(sums[1])>0
    return [float(sums[0]),float(sums[1])]


class LayerProbe(PortableTimelineWorker):
    def enable_pv_counterfactual(self):
        import compact_live as live
        import late_mixed_stripes as stripes
        import pv_features as cfg
        from pv_repair import grouped
        from normalize_direct_write import normalize_scatter
        assert not getattr(self,"_has_shadow",False)
        assert cfg.MODE==3 and cfg.GROUP_REPAIRS==2 and cfg.POLICY and cfg.HALF_LUT
        self._has_shadow=True
        self._measured=[]
        self._launches=0
        self._fingerprints={}
        original=live.run_tail
        def intercept(q,k,v,qs,ks,out,**opts):
            ctx=k.shape[1]
            if ctx not in (24576,32768):
                return original(q,k,v,qs,ks,out,**opts)
            layer=cfg.layer_number(opts["layer"])
            group=cfg.pairing(layer,ctx)
            seq=len(self._measured)
            assert (ctx,layer)==(24576+8192*(seq//48),seq%48),(ctx,layer,seq)
            builds=[]
            packets=[]
            orig_build=live.build_compact
            orig_mixed=stripes._mixed_launch
            def observe(*args,**kw):
                task=orig_build(*args,**kw)
                builds.append((task,args[6]))
                return task
            def tapped(native,*args,**kw):
                def issue(*values,**grid):
                    packets.append((native,values,grid))
                    return native(*values,**grid)
                return orig_mixed(issue,*args,**kw)
            live.build_compact=observe
            stripes._mixed_launch=tapped
            try:
                flags,actual_plan=original(q,k,v,qs,ks,out,**opts)
            finally:
                stripes._mixed_launch=orig_mixed
                live.build_compact=orig_build
            assert len(builds)==1 and len(packets)==2
            op,guard=builds[0]
            assert [p[1][14] for p in packets]==[0,192]
            assert [p[2]["clusters"] for p in packets]==[192,96]
            assert packets[0][0] is packets[1][0]
            native,operands,_=packets[0]
            digest=self._fingerprints.get(id(native))
            if not digest:
                digest=hashlib.sha256(native.blob).hexdigest()
                self._fingerprints[id(native)]=digest
                assert digest==hashlib.sha256((Path(__file__).parent/"long_variant"/
                    "p800_history_640_depth3.xpubin").read_bytes()).hexdigest()
            caps=operands[-1]
            assert caps.numel()==12 and tuple(caps[8:].cpu().tolist())==cfg.layer_budget(layer)
            assert out.data_ptr()!=operands[6].data_ptr()
            control=caps.clone()
            control[8:].fill_(1<<20 if group else 0)
            for active,inputs,grid in packets:
                assert inputs[-1].data_ptr()==caps.data_ptr() and inputs[18]==ctx
                active(*inputs[:-1],control,**grid)
                self._launches+=1
            ready,mac,ranges,_,finish=op.stages
            inverse=op.shift_reference[1]
            ranges((None,None,None,inverse,None))
            plan=live._select_repairs_vectorized(guard.cpu())
            ref=torch.empty_like(out)
            n=ref.numel()//128
            forward=inspect.getclosurevars(ranges).nonlocals["make"].forward
            assert forward.dtype==torch.int64 and forward.is_contiguous()
            normalize_scatter[(n//2048,)](operands[6],operands[7],ref.view(torch.int32),
                forward,n,2048,enable_fp_fusion=False)
            if plan:
                src=q if ctx in live.STRIDED_REPAIR_CONTEXTS else q.contiguous()
                fix=None
                if getattr(cfg,"TARGETED",0):
                    from pv_targeted import choose
                    fix=choose(op,src,k,v,qs,ks,plan,ref)
                (fix or grouped(src,k,v,qs,ks,plan,ref,live.REPAIR_COPY_BLOCK,bucketed=True))()
            # Spot-check the device reduction against full CPU FP64 sums.
            audit=self._launches<=192 and seq in (0,3,43,47,48,53,95)
            err,norm=energy(out,ref,audit)
            zero=not any(cfg.decoded_budgets(layer,ctx) if cfg.POLICY>=16 else cfg.decoded_budgets(layer))
            if zero:
                assert err==0. and actual_plan==plan
            def tiles(t):
                return sum(len(x) for w,x in t)
            self._measured.append([err,norm,tiles(actual_plan),tiles(plan),int(actual_plan!=plan),int(zero)])
            return flags,actual_plan
        live.run_tail=intercept
        return 0

    def read_pv_counterfactual(self):
        assert len(self._measured)==96 and len(set(self._fingerprints.values()))==1
        report=dict(rows=self._measured,binary=next(iter(self._fingerprints.values())),
                    additional_launches=192,total_extra=self._launches)
        self._measured=[]
        return report
