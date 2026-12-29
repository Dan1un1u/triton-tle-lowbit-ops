"""M160. Isolate Down output traffic and consumption, never a model arm."""
import json
from pathlib import Path

import torch

from bench_five import paired
import ffn_ops as ops
import ffn_return as math
import ffn_return_kernel as kernels
from ffn_dw_live import pack_checked
from ffn_candidate import mapped,restore
from ffn_isa import inspect
from ffn_place import finish
from ffn_prefill_router import mismatch
from moe_next import binary_id

BASE="p_u1"
PUBLICATION={"lane4_pub128":128,"lane4_pub256":256}
CASES={BASE:None,"hi8":0,"peak16":16,"peak64":64,"binary16":-16,"binary64":-64}


def formats_for(direct,row,lane=False):
    if lane:
        assert not direct and not row
        return {BASE:None,"binary16":-16,"linear4":-4,"lane4":-404,"lane4_packed":-804}
    formats=dict(CASES)
    if direct:
        formats={k:v for k,v in formats.items() if v is None or v>0}
        formats.update({k+"_direct":v for k,v in formats.items() if v is not None})
    if row:
        formats.update({k+"_row":v for k,v in formats.items() if v is not None})
    return formats


def peak_domain(peak):
    limits=(float(peak.min()),float(peak.max()))
    ok=(peak==0)|((peak>=2.**-32)&(peak<2.**32))
    assert bool(ok.all()),limits
    return limits


def reference(source,g):
    if g is None: return (source,),source
    if g==0:
        bits=source.view(torch.int16)
        q=(bits>>8).to(torch.uint8)
        return (q,),(q.to(torch.int16)<<8).view(torch.bfloat16)
    if g in (-404,-804):
        q,s=math.encode(source,4,"lane","binary")
        h=(s.view(torch.int32)>>23).to(torch.uint8)
        assert torch.equal((h.int()<<23).view(torch.float32),s)
        restored=math.unpack(q,s,"lane")
        if g==-804:q=math.groups(q,4,"lane").reshape(-1,2048).contiguous()
        return (q,h),restored
    if g==-1204:
        return math.scaled_lane(source)
    if g>0:
        q,s=math.encode(source,g,"linear","127over")
        h=math.groups(source,g,"linear").float().abs().amax(2).bfloat16()
        assert torch.equal(h.float()*(1./127.),s)
    else:
        q,s=math.encode(source,-g,"linear","binary")
        h=(s.view(torch.int32)>>23).to(torch.uint8)
        assert torch.equal((h.int()<<23).view(torch.float32),s)
    return (q,h),math.unpack(q,s,"linear")


def checks(d,buf,consumer,tag,sample,g):
    escape=g is not None and -2254<=g<=-2015
    relative=g in (-3000,-3001)
    if escape:
        import ffn_escape
        v,info=ffn_escape.audit(d,buf,-g-2000)
        wrong=info["wrong"]
    else:
        if g in (-4010,-4014):
            from ffn_e4m5 import reference as e4_reference
            ref,v,domain=e4_reference(d,-g-4000)
        elif g in (-1304,-1404):
            import ffn_continuous
            ref,v=ffn_continuous.reference(d,g==-1404)
        elif relative:
            from ffn_relative import reference as relative_reference
            ref,v=relative_reference(d,g==-3001)
        else:
            ref,v=reference(d["down"],g)
        wrong=[int(mismatch(a,b)) for a,b in zip(buf,ref,strict=True)]
    # Reference mix uses PyTorch with the experimentally identified FP32
    # tree. Independently apply the original consumer to the decoded data.
    ref_mix=math.merge(v,d["inverse"],d["weights"],d["factor"])
    norm="next_gamma" in d
    out=consumer(tag,buf,False)[0]
    rated=consumer(tag,buf,norm)
    if g in (-1204,-1304,-1404,-4010,-4014):
        # Exact FP32 expansion has more than BF16 precision. Pass the
        # independently merged BF16 into the production postprocessing
        # with one identity route, avoiding an extra projection rounding.
        if norm:
            weights=torch.zeros_like(d["weights"])
            weights.view(-1,8)[:,0]=1.
            inverse=torch.arange(65536,device=weights.device,dtype=d["inverse"].dtype)
            meta=dict(d,weights=weights,inverse=inverse,factor=1.)
            control=finish(ref_mix.repeat_interleave(8,0),"tier61",meta,True)
        else:
            control=(ref_mix,)
    else:
        control=finish(v,"tier61",d,norm)
    post=[int(mismatch(x,y)) for x,y in zip(rated,control,strict=True)]
    same=math.distance(out,ref_mix)
    deviation=math.distance(ref_mix,d["out"])
    spot=dict(message_mismatch=wrong,post_mismatch=post,merge_mismatch=int(mismatch(out,ref_mix)),
              implementation=same,algorithm=deviation,message_bytes=sum(z.numel()*z.element_size() for z in buf),
              down=math.distance(v,d["down"]),transport="byte_only" if g==0 else "group" if g else "BF16")
    if norm:
        # The direct panel layout permutes codes, but the comparison is in
        # the same layout. Inspect both residual and downstream QKV input.
        spot["next_residual"]=math.distance(rated[0],finish(d["down"],"tier61",d,norm)[0])
    spot["exact"]=not any(wrong+post+[spot["merge_mismatch"]])
    spot["ok"]=spot["exact"] and same["l2"]<.01
    if relative:
        spot.update(transport="relative BF16 exponent, E5M6",scale_read_bytes=65536*4)
        assert not spot["down"]["zero_bad"] and spot["down"]["max"]<=1./129.+1.e-6
    if g in (-4010,-4014):
        spot.update(transport="E4M5 after applying weight scale only",scale_read_bytes=65536*4,domain=domain)
    if escape:
        spot.update(escape=info,transport="BF16 exponent window, exact")
        assert deviation["l2"]==0 and spot["down"]["l2"]==0
    if g==-1204:
        assert not spot["down"]["zero_bad"] and spot["down"]["max"]<=1./102.+1.e-6
        spot["transport"]="4x int8, 6+2 scale, FP32 reconstructed, nearest ties away"
    if g in (-1304,-1404):
        spot["transport"]="4x int8, 6+2 step, truncated reciprocal, ties even"
        spot["input"]="FP32" if g==-1404 else "BF16"
    sample["checks"][tag]=spot
    if tag==BASE: assert spot["ok"] and deviation["l2"]==0,spot
    return rated


def one(d,report,args):
    w=pack_checked(d["dw"],60)
    packet=mapped(ops.maps(d["counts"]),BASE)
    live="next_gamma" in d
    sample=dict(site=d["call"],checks={})
    if args.relative:
        from ffn_relative import bounds
        sample["relative_range"]=bounds(d)
    known={}
    expected={}
    choices=report["formats"]
    handles={k:{} for k in choices}

    def send(k,probe=False):
        stamp=handles[k] if probe else None
        if k==BASE:
            return (restore(d["mid"],d["scale"],w,d["dws"],packet,BASE,stamp),)
        pub=256 if args.relative and k.endswith("256") else PUBLICATION.get(k,64)
        return kernels.send(d["mid"],w,d["scale"],d["dws"],packet[2],choices[k],stamp,
                            fast="_direct" in k,publish=pub)

    def consume(k,buf,norm,probe=False):
        stamp=handles[k] if probe else None
        if k==BASE: return finish(buf[0],"tier61",d,norm,stamp)
        return kernels.receive(buf,d,norm,-1204 if args.continuous else choices[k],stamp,
                               row=k.endswith("_row") or args.lane_transport or args.escape or args.relative or args.continuous or args.e4m5)

    for k in choices:
        if "_direct" in k:
            pair=k.replace("_direct","")
            sample.setdefault("peak_domain",{})[k]=peak_domain(known[pair][1])
        known[k]=send(k,True)
        expected[k]=checks(d,known[k],lambda key,v,n:consume(key,v,n,True),k,sample,choices[k])
        if args.continuous and k in ("bf_even","raw_even"):
            for name in handles[k].keys()-{"send"}:
                assert binary_id(handles[k][name])==binary_id(handles["lane4_fraction"][name])
        if args.relative and k.endswith("256"):
            ctrl=k.removesuffix("_256")
            assert all(not mismatch(a,b) for a,b in zip(known[k],known[ctrl],strict=True))
            assert all(not mismatch(a,b) for a,b in zip(expected[k],expected[ctrl],strict=True))
        if args.lane_transport and k!=BASE:
            if k in PUBLICATION:
                ctrl="lane4_fraction"
                assert all(not mismatch(a,b) for a,b in zip(known[k],known[ctrl],strict=True))
                assert all(not mismatch(a,b) for a,b in zip(expected[k],expected[ctrl],strict=True))
                for name in handles[k].keys()-{"send"}:
                    assert binary_id(handles[k][name])==binary_id(handles[ctrl][name])
            code=handles[k]["send"].asm["amdgcn"]
            sample.setdefault("send_ops",{})[k]={op:code.count(op) for op in
                ("v_mmac","s_barrier","ds_bpermute","ds_read","ds_write","v_max","v_fma_f32")}
            if k=="lane4_packed" and "lane4" in choices:
                q,h=known["lane4"]
                assert not mismatch(math.groups(q,4,"lane").reshape_as(q),known[k][0])
                assert not mismatch(h,known[k][1])
                assert all(not mismatch(a,b) for a,b in zip(expected[k],expected["lane4"],strict=True))
        if "_direct" in k:
            # Reuse the exact same downstream program. Encoding changes
            # neither the scales nor any decoded contribution.
            assert all(not mismatch(a,b) for a,b in zip(known[k],known[pair],strict=True))
            assert all(not mismatch(a,b) for a,b in zip(expected[k],expected[pair],strict=True))
            for name in handles[k].keys()-{"send"}:
                assert binary_id(handles[k][name])==binary_id(handles[pair][name])
            code=handles[k]["send"].asm["amdgcn"]
            sample.setdefault("direct_isa",{})[k]={op:code.count(op) for op in
                                       ("v_rcp_f32","v_div_fixup_f32","v_fma_f32","v_pk_fma_f32","v_mmac")}
            assert "v_rcp_f32" in code and "v_div_fixup_f32" not in code
        if k.endswith("_row"):
            same=k.removesuffix("_row")
            assert binary_id(handles[k]["send"])==binary_id(handles[same]["send"])
            assert all(not mismatch(a,b) for a,b in zip(known[k],known[same],strict=True))
        for name,h in handles[k].items():
            a=binary_id(h)
            assert report["binaries"].setdefault(k+"_"+name,a)==a
            if a["sha256"] not in report["isa"]:
                report["isa"][a["sha256"]]=inspect(h)
            report["limits"].setdefault(k+"_"+name,dict(lds=h.metadata.shared,waves=h.metadata.num_warps))
        z=sample["checks"][k]
        print("M160",d["call"],k,z["message_mismatch"],z["post_mismatch"],z["merge_mismatch"],
              z["algorithm"]["l2"],flush=True)

    # Diagnostic results are saved even when a compressed-message arm
    # changes arithmetic. Do not time unverified messages as optimizations.
    allowed=[k for k in choices if sample["checks"][k]["ok"]]
    assert allowed and allowed[0]==BASE
    if len(allowed)<2: raise AssertionError("no valid compressed-message implementation")
    for metric,call in (("down",lambda k:send(k)),
                        ("restore_mix",lambda k:consume(k,known[k],live)),
                        ("down_to_next",lambda k:consume(k,send(k),live))):
        if args.escape:
            import ffn_escape
        t,res=paired({k:lambda k=k:call(k) for k in allowed},rounds=report["rounds"],burst=args.burst,
                     graph_check=ffn_escape.graph_equal if args.escape else torch.equal)
        for k,z in res.items():
            ref=(known if metric=="down" else expected)[k]
            if metric=="down" and args.escape and k!=BASE:
                import ffn_escape
                assert ffn_escape.same(z,ref)
            else:
                assert all(not mismatch(a,b) for a,b in zip(z,ref,strict=True))
        sample[metric]=t
        print("M160",d["call"],metric,t["median_us"],flush=True)
        del res
    return sample


def study(paths,report,args,load):
    formats=formats_for(args.direct_peak,args.row_receive,args.lane_transport)
    if args.e4m5:
        formats={BASE:None,"lane4_fraction":-1204,"e4m5_10":-4010,"e4m5_14":-4014}
    if args.continuous:
        from ffn_continuous import verify_inverse
        report["checked_rcp"]=verify_inverse()
        formats={BASE:None,"lane4_fraction":-1204,"bf_even":-1304,"raw_even":-1404}
    if args.relative:
        formats={BASE:None,"chop":-3000,"nearest":-3001,"chop_256":-3000,"nearest_256":-3001}
    if args.escape:
        import ffn_escape
        report["sweep"]={str(t):ffn_escape.check_all("cuda",t) for t in (126,134)}
        formats={BASE:None,"exp126":-2126,"exp134":-2134}
    if args.fractional_steps:
        from ffn_lane_probe import grid
        report["four_codes"]=grid()
        formats={BASE:None,"lane4_packed":-804,"lane4_fraction":-1204}
        if args.publish_width:
            formats={BASE:None,"lane4_fraction":-1204,**{k:-1204 for k in PUBLICATION}}
            report["publish_columns"]={"lane4_fraction":64,**PUBLICATION}
        print("M166",report["four_codes"],flush=True)
    report.update(diagnostic=True,formats=formats,limits={},control=BASE,scope="transport research only")
    for path in paths:
        report["tests"].append(one(load(path),report,args))
        Path("ffn-transport.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    report["verified"]=True
    Path("ffn-transport.json").write_text(json.dumps(report,allow_nan=False)+"\n")
