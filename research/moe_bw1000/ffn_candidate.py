"""Experimental, opt-in Prefill branches. All scales and both BF16 roundings retained."""
import torch
import triton
import triton.language as tl

from qwen3_int8.int8_gemm import _scaled_gemm_tile
import ffn_ops as ops
from ffn_recipe import EXACT,SHORT,SCALES,WRAP,routing,packet,dual,layout,descriptor,load_priority,PITCH,DW
from ffn_recipe import GROUPED,GATE_PAIR,DOWN_PAIR,OWNER_BF,OWNER_GATE,COL_GATE,COL_DOWN


@triton.jit
def _down_strip(X,W,XS,WS,Ends,TileEnds,Owner,Y,N:tl.constexpr):
    # Slice offset is carried by the base addresses of W and WS. Keep
    # the physical 2048 x 768 expert pitch and the S296 K loop exactly.
    pid=tl.program_id(0)
    tile=pid//(N//128)
    col=pid%(N//128)
    e=tl.load(Owner+tile)
    if e<128:
        start=tl.load(Ends+e-1,e>0,0)
        stop=tl.load(Ends+e)
        first=tl.load(TileEnds+e-1,e>0,0)
        pid2=(tile-first)*(N//128)+col
        _scaled_gemm_tile(X+start*768,W+e*(2048*768),XS+start,WS+e*2048,
                          Y+start*N,pid2,stop-start,N,768,768,1,768,1,N,1,128,128,128)


@triton.jit
def _mix_strip(Y,Weights,Inv,Z,Factor:tl.constexpr,N:tl.constexpr):
    pid=tl.program_id(0)
    token=pid//(N//256)
    col=(pid%(N//256))*256+tl.arange(0,256)
    r=token*8+tl.arange(0,8)
    idx=tl.load(Inv+r)
    v=tl.load(Y+idx[:,None]*N+col[None,:]).to(tl.float32)
    p=tl.load(Weights+r).to(tl.float32)
    z=tl.sum(v*p[:,None],axis=0)
    tl.store(Z+token*2048+col,z*Factor)


STRIPS={"strip2048":2048,"strip1024":1024,"strip512":512,"strip256":256}


def strips(d,c,s,inv,n,store=None):
    """A single scratch strip circulates. Copy for all-intermediate checks only."""
    meta=ops.maps(d["counts"])
    buf=torch.empty((65536,n),device=c.device,dtype=torch.bfloat16)
    z=torch.empty((8192,2048),device=c.device,dtype=torch.bfloat16)
    ws=d["dws"].view(128,2048)
    evidence=[]
    for lo in range(0,2048,n):
        k=_down_strip[(ops.TILES*(n//128),)](c,d["dw"][:,lo:lo+n],s,ws[:,lo:lo+n],*meta,buf,n,
                                           num_warps=8,num_stages=2,enable_fp_fusion=False)
        q=_mix_strip[(8192*(n//256),)](buf,d["weights"],inv,z[:,lo:lo+n],d["factor"],n,
                                       num_warps=1,num_stages=1,enable_fp_fusion=False)
        if store is not None:
            assert store.setdefault("down",k) is k and store.setdefault("mix",q) is q
            evidence.append(buf.clone())
    return torch.cat(evidence,dim=1) if evidence else buf,z


def mapped(meta,arm):
    if not packet(arm): return meta
    from ffn_packets import describe
    pack=describe(meta)[:639]
    if dual(arm):
        # One int of padding keeps the Down pointer aligned, so this ablation
        # uses the same compiled Down object as M27.
        pack=torch.cat([meta[2][:639],pack.new_zeros(1),pack])
    return meta[0],meta[1],pack


def view(meta,arm,gate):
    if not dual(arm): return meta
    assert meta[2].numel()==1279
    return meta[0],meta[1],meta[2][:639] if gate else meta[2][640:]


def project(d,meta,arm,store=None):
    from ffn_recipe import WIDE,SIBLING
    assert d["x"].shape==(8192,2048) and d["x"].stride()==(PITCH.get(arm,2048),1)
    if arm in OWNER_GATE:
        from ffn_owner_gate import gate
        return gate(d,meta[2],OWNER_GATE[arm],store)
    if arm in COL_GATE:
        from ffn_gate_direct import gate
        return gate(d,meta[2],*COL_GATE[arm],store)
    if arm in ("p_issue","p_duet"):
        from ffn_issue_live import project as issue
        return issue(d,meta[2],store)
    if arm in GATE_PAIR:
        from ffn_scaled import gate
        return gate(d,meta[2],GATE_PAIR[arm],store)
    if arm in SIBLING:
        from ffn_siblings import run
        return run(d,meta[2],SIBLING[arm],store)
    if arm in PITCH:
        from ffn_pitch import produce
        return produce(d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],PITCH[arm],True,store)
    if arm in WIDE:
        from ffn_width import full_gate
        return full_gate(d,meta,arm,store)
    if arm in SHORT and SHORT[arm][0]:
        from ffn_partial import adaptive
        return adaptive(d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],True,
                        SHORT[arm][0],store,load_priority(arm,True),
                        EXACT[arm][0]-1,SCALES.get(arm,(0,0))[0],WRAP.get(arm,(False,False))[0])
    mode=EXACT.get(arm,(-1,None))[0]
    if mode==-1: return ops.gate(d,meta,store)
    import ffn_round
    assert mode in (1,9,10)
    # These programs do not read a table. Pass an already live FP32 pointer.
    return ffn_round.gate(d,view(meta,arm,True),d["xs"],mode,store,packet(arm) and not dual(arm))


def restore(c,s,w,ws,meta,arm,store=None):
    assert getattr(w,"_ffn_panel_mode",None)==DW.get(arm)
    if arm in GROUPED:
        from ffn_restore4 import run
        return run(c,w,s,ws,meta[2],DW[arm],GROUPED[arm],store)
    if arm=="p_duet":
        from ffn_duet_live import down
        return down(c,w,s,ws,meta[2],store)
    if arm in DOWN_PAIR:
        from ffn_scaled import down as paired_down
        return paired_down(c,w,s,ws,meta[2],DOWN_PAIR[arm],store)
    if arm in COL_DOWN:
        from ffn_down_direct import run
        return run(c,w,s,ws,meta[2],COL_DOWN[arm],store)
    if arm in OWNER_BF:
        from ffn_owner_dw import run
        return run(c,w,s,ws,meta[2],OWNER_BF[arm],store)
    if arm in DW:
        from ffn_quarter_dw import run
        return run(c,w,s,ws,meta[2],DW[arm],store)
    if arm in SHORT and SHORT[arm][1]:
        from ffn_partial import adaptive
        return adaptive(c,w,s,ws,None,meta[2],False,SHORT[arm][1],store,
                        load_priority(arm,False),9,SCALES.get(arm,(0,0))[1],WRAP.get(arm,(False,False))[1])
    key=EXACT.get(arm,(None,"s296"))[1]
    if key=="s296": return ops.down(c,s,w,ws,meta,store)
    import ffn_output
    return ffn_output.down(c,s,w,ws,view(meta,arm,False),key,store,packet(arm))


def _encode(h,arm,store=None):
    if arm!="p_duet": return ops.encode(h,store)
    from ffn_encoder_live import encode
    return encode(h,arm,store)


def forward(d,arm,store=None):
    if arm in EXACT:
        # Keep both map constructions for the post-sort projection ablation.
        inv=ops.invert(d["order"])
        h=project(d,mapped(ops.maps(d["counts"]),arm),arm,store)
        c,s=_encode(h,arm,store)
        y=restore(c,s,d["dw"],d["dws"],mapped(ops.maps(d["counts"]),arm),arm,store)
        return c,s,y,ops.merge(y,d["weights"],inv,d["factor"],store)
    if arm in ("bucket","bucket_maps"):
        # The post-sort interval intentionally excludes routing on both sides.
        return ops.control(d,store)
    inv=ops.invert(d["order"])
    h=ops.gate(d,ops.maps(d["counts"]),store)
    c,s=ops.encode(h,store)
    if arm in STRIPS:
        y,z=strips(d,c,s,inv,STRIPS[arm],store)
        return c,s,y,z
    raise ValueError(arm)


def routed(d,arm,ids,store=None,validate=False,prepared=None):
    from ffn_native import bucket
    shared=routing(arm)=="bucket_maps"
    if prepared is not None:
        assert arm in ("p_top8","p_u1","p_issue","p_duet",*COL_GATE,*COL_DOWN) and layout(arm,shared)==2
    order,counts,inv,*maps=prepared if prepared is not None else bucket(ids,layout(arm,shared))
    if validate:
        assert torch.equal(counts,d["counts"]) and torch.equal(order,d["order"])
        assert torch.equal(inv,d["inverse"])
        if shared:
            assert all(torch.equal(a,b) for a,b in zip(maps,mapped(ops.maps(counts),arm)))
    h=project(dict(d,order=order),maps if shared else ops.maps(counts),arm,store)
    c,s=_encode(h,arm,store)
    y=restore(c,s,d["dw"],d["dws"],maps if shared else ops.maps(counts),arm,store)
    return c,s,y,ops.merge(y,d["weights"],inv,d["factor"],store)


def counters(record,d,meta,h,c,s,y,z,arms):
    """Launch the exact projection code and validate its destination on every replay."""
    for arm in arms:
        assert arm in EXACT
        args=mapped(meta,arm)
        st={}
        gate_input=d
        physical=d["x"]
        if arm in PITCH:
            from ffn_pitch_live import prepare
            gate_input=prepare(d,arm,st)
            # Serialize the whole allocation, not a compact copy of its
            # logical view. Clear only private padding before recording.
            pitch=PITCH[arm]
            a=gate_input["x"]
            assert a.storage_offset()==0 and a.stride()==(pitch,1)
            physical=a.as_strided((8192,pitch),(pitch,1))
            physical[:,2048:].zero_()
            assert torch.equal(physical[:,:2048],d["x"])
        gate=project(gate_input,args,arm,st)
        from ffn_encoder_live import enabled
        if enabled(arm):
            newc,news=_encode(gate,arm,st)
            assert torch.equal(c,newc) and torch.equal(s.view(torch.int32),news.view(torch.int32))
            record("encode_"+arm,4096,st["encode"],[gate,torch.zeros_like(c)],news)
        dw=d["dw"]
        if arm in DW:
            from ffn_dw_live import pack_checked
            dw=pack_checked(dw,DW[arm])
        down=restore(c,s,dw,d["dws"],args,arm,st)
        assert torch.equal(gate.view(torch.int16),h.view(torch.int16))
        assert torch.equal(down.view(torch.int16),y.view(torch.int16))
        short_gate,short_down=SHORT.get(arm,(0,0))
        if short_gate:
            from ffn_recipe import WIDE
            record("gate_"+arm,ops.TILES*(6 if arm in WIDE else 12),st["gate"],
                   [physical,d["w"],gate_input["xs"],d["ws"],d["order"],args[2]],gate)
        elif EXACT[arm][0]>=0:
            record("gate_"+arm,ops.TILES*12,st["gate"],
                   [d["x"],d["w"],d["xs"],d["ws"],*view(args,arm,True),d["order"],d["xs"]],gate)
        if arm in DW:
            record("down_"+arm,ops.TILES*8,st["down"],[c,dw,s,d["dws"],args[2]],down)
        elif short_down:
            record("down_"+arm,ops.TILES*16,st["down"],
                   [c,d["dw"],s,d["dws"],c,args[2]],down)
        elif EXACT[arm][1]!="s296":
            record("down_"+arm,ops.TILES*16,st["down"],
                   [c,d["dw"],s,d["dws"],*view(args,arm,False)],down)


class Live:
    """Only replace the 8192-token sorted dispatch. Decode is an existing graph."""
    def __init__(self,worker,arm,verify=False):
        from vllm_hcu.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod as Method)
        from ffn_native import bucket_call
        self.method=Method
        self.old=Method.apply
        self.arm=arm
        self.variant=arm.removesuffix("+cross")
        if self.variant in DW:
            self.bank=worker._ffn_pair.bank
            assert self.bank.mode==DW[self.variant]
            assert not (self.bank.compact and verify)
        self.writer=None
        if self.variant in PITCH:
            from ffn_pitch_live import Writer
            self.writer=Writer(worker,self.variant,verify)
        self.route=routing(self.variant)
        self.gate_mode,self.down_mode=EXACT.get(self.variant,(-1,"s296"))
        self.verify=verify
        self.verified=[]
        if verify:
            self.loads=[]
            assert self.variant in EXACT and self.down_mode!="s296"
            self.reference_handles={}
            self.reference_meta=None
        assert self.route in ("s296","bucket","bucket_maps")
        self.shared=self.route=="bucket_maps"
        self.calls=0
        self.panel=ops.routing.fused_gate_swiglu.__self__
        self.mixer=worker._pv_mixer
        assert self.panel.panel=="pack4_kn" and self.mixer.cols==256
        self.apply0=ops.gate_panel.apply
        self.maps=None
        self.lib=bucket_call()[1] if self.route!="s296" else None
        self.selection=None
        if self.variant in ("p_top8","p_issue","p_duet"):
            from ffn_selection import Selection
            self.selection=Selection(verify)

    def install(self):
        from ffn_live import Stamp
        from ffn_budget import serving
        self.budget=serving(self.arm)
        if self.selection: self.selection.install()
        if self.writer: self.writer.install()
        from ffn_encoder_live import enabled
        self.use_guarded=enabled(self.variant)
        if self.use_guarded:
            import ffn_step_device
            self.encode=Stamp(ffn_step_device,"_stored")
        else:
            self.encode=Stamp(ops.gate_panel,"_encode_product")
        if self.down_mode=="s296":
            self.down=Stamp(ops.expert,"_down_projection")
        elif self.variant in GROUPED:
            import ffn_restore4
            self.down=Stamp(ffn_restore4,"_down_scale")
        elif self.variant=="p_duet":
            import ffn_duet_live
            self.down=Stamp(ffn_duet_live,"issued")
        elif self.variant in DOWN_PAIR:
            import ffn_scaled
            self.down=Stamp(ffn_scaled,"_store4_pair")
        elif self.variant in OWNER_BF:
            import ffn_owner_dw
            self.down=Stamp(ffn_owner_dw,"_owner_bf")
        elif self.variant in DW:
            import ffn_quarter_dw
            self.down=Stamp(ffn_quarter_dw,"_store4")
        elif self.variant in SHORT and SHORT[self.variant][1]:
            import ffn_partial
            self.down=Stamp(ffn_partial,"down_kernel")
        else:
            import ffn_output
            self.down=Stamp(ffn_output,"_output")
        if self.gate_mode!=-1:
            # Keep old handle + digest intact. Each replacement must register
            # its own JIT object on all 192 launches before the control is restored.
            self.old_handles=self.panel.handles,self.panel.digests
            self.panel.handles,self.panel.digests={},{}
        if self.route=="s296": return
        def apply0(method,*args,**kw):
            return self.run(method,*args,**kw)
        self.method.apply=apply0
        if self.shared:
            ops.gate_panel.apply=self.apply_panel

    def apply_panel(self,x,w,xs,ws,counts,order,name,**kw):
        assert self.maps is not None and name=="pack4_kn" and not kw
        k={}
        h=project(dict(x=x,w=w,xs=xs,ws=ws,order=order),self.maps,self.variant,k)
        if self.verify:
            control=ops.gate(dict(x=x.contiguous(),w=w,xs=xs,ws=ws,order=order),self.reference_meta,
                             self.reference_handles)
            assert torch.isfinite(control).all() and torch.isfinite(h).all()
            assert torch.equal(control.view(torch.int16),h.view(torch.int16)),self.calls
            del control
        c,s=_encode(h,self.variant)
        if self.verify and self.use_guarded:
            cc,ss=ops.encode(h,self.reference_handles)
            assert torch.equal(c,cc) and torch.equal(s.view(torch.int32),ss.view(torch.int32)),self.calls
        return c,s,k["gate"],None

    def run(self,method,layer,x,topk_weights,topk_ids,shared_experts_input=None,use_nn_moe=False,
            i_q=None,i_s=None,shared_output=None,routed_scaling_factor=None):
        if x.shape!=(8192,2048):
            # Single-copy jobs have no row-major backup. A surprise eager
            # fallback would silently reinterpret the physical weight.
            if self.variant in DW and self.bank.compact:
                raise RuntimeError("the packed-only replay requires 8192-row chunks and graph Decode")
            return self.old(method,layer,x,topk_weights,topk_ids,shared_experts_input,use_nn_moe,
                            i_q,i_s,shared_output,routed_scaling_factor)
        from ffn_native import bucket
        r=ops.routing
        assert layer.global_num_experts==128 and layer.expert_map is None
        assert not layer.apply_router_weight_on_input and shared_output is None
        assert topk_weights.is_contiguous() and topk_ids.shape==(8192,8)
        assert all(r.pipeline._prefill_feature(k) for k in ("expert_read_token","expert_fusion","routing"))
        codes,scales=r.shared._take_codes(x)
        if self.selection:
            order,counts,inv,*meta=self.selection.take(topk_weights,topk_ids)
        else:
            order,counts,inv,*meta=bucket(topk_ids,layout(self.variant,self.shared))
        if self.verify:
            old,hist=ops.sorting(topk_ids)
            self.loads.append(hist.detach().reshape(-1).clone())
            assert torch.equal(order,old) and torch.equal(hist,counts)
            assert torch.equal(inv,ops.invert(old))
            self.reference_meta=ops.maps(hist)
            assert all(torch.equal(u,v) for u,v in zip(meta,mapped(self.reference_meta,self.variant)))
        if self.shared: self.maps=meta
        r.pipeline._record_feature("expert_read_token")
        c,s=r.fused_gate_swiglu(codes,layer.w13_weight,scales,layer.w13_weight_scale,counts,
                               tile_m=64,tile_n=128,tile_k=64,warps=4,stages=1,route_order=order)
        if self.shared:
            w=layer.w2_weight
            if self.variant in DW: w=self.bank.lookup(w,self.calls%48)
            y=restore(c,s,w,layer.w2_weight_scale,self.maps,self.variant)
            if self.verify:
                control=ops.down(c,s,layer.w2_weight,layer.w2_weight_scale,
                                 self.reference_meta,self.reference_handles)
                assert torch.isfinite(control).all() and torch.isfinite(y).all()
                assert torch.equal(control.view(torch.int16),y.view(torch.int16)),self.calls
                self.verified.append((self.calls,self.calls//48,self.calls%48))
                self.reference_meta=None
                del control
            self.maps=None
        else:
            y=r.indexed_down(c,layer.w2_weight,s,layer.w2_weight_scale,counts,
                             tile_m=128,tile_n=128,tile_k=128,warps=8,stages=2)
        r.pipeline._record_feature("expert_fusion")
        z=torch.empty_like(x)
        factor=1.0 if routed_scaling_factor is None else routed_scaling_factor
        r._combine_routes[(8192,2)](y,topk_weights,inv,z,2048,factor,
                                     num_warps=4,num_stages=1,enable_fp_fusion=False)
        for name in ("gate_up","swiglu","down"):
            r.shared._count(name,8192)
        r.pipeline._record_feature("routing")
        self.calls+=1
        return z

    def finish(self):
        self.method.apply=self.old
        ops.gate_panel.apply=self.apply0
        if self.route=="s296": self.calls=self.down.calls
        assert self.calls==192 and self.maps is None
        binaries=dict(gate=self.panel.digests["pack4_kn"],mix=self.mixer.binary,
                      encode=self.encode.finish(),down=self.down.finish())
        if self.writer: binaries["rms"]=self.writer.finish()
        if self.gate_mode!=-1:
            self.panel.handles,self.panel.digests=self.old_handles
        result=dict(arm=self.arm,calls=self.calls,binaries=binaries,maps="once" if self.shared else "twice")
        if self.selection: result["selection"]=self.selection.finish()
        if self.writer: result["pitch"]={"calls":self.writer.calls,"stride":self.writer.pitch}
        if self.variant in DW: result["down_panel"]={"calls":self.calls,"mode":self.bank.mode}
        if self.variant in DW and self.bank.compact: result["single_copy"]=True
        if packet(self.variant): result.update(descriptor=descriptor(self.variant))
        if self.verify:
            from moe_next import binary_id
            from ffn_padding import describe
            result["load"]=describe(torch.stack(self.loads).cpu())
            assert self.verified==[(k,k//48,k%48) for k in range(192)]
            result["verified"]=dict(launches=len(self.verified),untimed=True,
                route_elements=192*65536,gate_elements=192*65536*768,
                down_elements=192*65536*2048,bit_differences=0,
                reference={k:binary_id(v) for k,v in self.reference_handles.items()})
            if self.use_guarded:
                from ffn_encoder_live import valid
                valid(result["verified"]["reference"]["encode"],binaries["encode"])
                result["verified"].update(encode_elements=192*65536*768,scale_elements=192*65536)
        if self.lib: result["route_sha256"]=self.lib
        if self.budget: self.budget.finish(result)
        return result
