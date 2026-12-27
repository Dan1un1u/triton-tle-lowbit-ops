"""Change buffering or compress the K scale input in the real early kernel.

No change to P, accumulation order, event order, calibrated positions or layout
of the outputs. The packed scale precondition is outside this micro-timer.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
from prefix_flow import once,STEM

# V=2 throughout. The stripe after the score buffers contains the causal mask.
# Give the mask a disjoint home if all four half-precision score slots are used.
CONFIGS={"s2p3":(2,3,False), "s3p2":(3,2,False), "s3p4":(3,4,False),
         "s4p3":(4,3,False), "s4p4":(4,4,False),
         "k3":(3,3,True), "k4":(4,4,True)}


def vary(src,score,p,compact):
    assert "extra DMA buffer" in src and "staged Q touches" in src
    assert 2<=score<=4 and 2<=p<=4
    code=once(src,"constexpr int score_slots=3;",f"constexpr int score_slots={score};")
    code=once(code,"constexpr int prob_slots=PV_EARLY_P_SLOTS;",f"constexpr int prob_slots={p};")
    code=once(code,"constexpr int mask_half=score_buffer+score_slots*packed_pitch;",
              """constexpr int mask_half=score_slots<=3 ?
                  score_buffer+3*packed_pitch : output_scratch+2*pv_numerator_bytes;
static_assert(score_buffer+score_slots*packed_pitch<=factor_acc,"score vs scale");""")
    code=once(code,'static_assert(half_cutoff+rows*sizeof(uint16_t)<=factor_acc, "Mask overlaps K scales");',
              '''constexpr int short_k_base=21*65536-slots*keys*sizeof(uint16_t);
static_assert(half_cutoff+rows*sizeof(uint16_t)<=(score_slots<=3 ? factor_acc : short_k_base),
              "Mask collides with live data");
static_assert(output_scratch+2*pv_numerator_bytes<=short_k_base,"K copy collides with output");''')
    if compact:
        # Reuse the K640 batch-shuffle contract. Credit 16 guards both
        # compressed SRAM and expanded K scale, down to the last EW user.
        code=once(code,
            '''            dma_rect(load_engine,k_scale_base+slot*k_scale_bytes,
                     reinterpret_cast<uint64_t>(key_steps+key*packed_bank),bank_bytes,keys,1);''',
            '''            dma_rect(load_engine,short_k_base+slot*keys*sizeof(uint16_t),
                     reinterpret_cast<uint64_t>(key_steps+key),keys*sizeof(uint16_t),1,1);''')
        code=once(code,'''            bank_signal<Base>(7);
            bank_signal<Base>(6);''',
            '''            bank_signal<Base>(7);
            lock(shuffle_engine);
            __builtin_xpu_ds_cfg(3,0,0);
            __builtin_xpu_ds_cfg(0,0,1);
            __builtin_xpu_ds_cfg(keys,0,14);
            __builtin_xpu_ds_cfg(packed_bank,0,13);
            __builtin_xpu2_shuffle_batch(
                reinterpret_cast<void*>(k_scale_base+slot*k_scale_bytes),
                reinterpret_cast<const void*>(short_k_base+slot*keys*sizeof(uint16_t)),keys,4);
            unlock(shuffle_engine);
            __builtin_xpu_xfence();
            bank_signal<Base>(6);''')
    # Neither the task's seven helper roles nor the handshake has changed.
    for op in ("bank_signal<","bank_wait<","__builtin_xpu_xsignal(","__builtin_xpu_xwait("):
        assert code.count(op)==src.count(op)
    return code


def generate(root):
    header=(root/"p800_pv_config.hpp").read_text()
    for key,val in (("PV_SHORT",1),("PV_EARLY_P_SLOTS",3),("PV_EARLY_V_SLOTS",2)):
        assert f"#define {key} {val}" in header.splitlines()
    src=(root/(STEM+".xpu")).read_text()
    for name,params in CONFIGS.items():
        code=vary(src,*params)
        symbol="px_ring_"+name
        (root/(symbol+".xpu")).write_text(once(code,"void "+STEM+"(","void "+symbol+"("))


def key_counts(n):
    # Actual descriptor sizes. Last causal tiles still prefetch a full K scale stripe.
    assert n in (8192,16384)
    loads=sum(1+(n-8192+(i//32)*512+(i%8)*64)//384 for i in range(512))
    return dict(tiles=loads,expanded_bytes=loads*384*128,compact_bytes=loads*384*2)


def bench(n,persistence=False):
    import compact_full as full
    import torch
    from boundary import prepare,capture
    from block_times import replay
    from prefix_cost import cells
    graphs,check,held,_,_,meta=prepare(n,0)
    task=graphs["custom"]
    task.with_host()
    check()
    ref=held[-1].clone()
    ready,matrices=task.known["launch"].stages[:2]
    packet=ready()
    c=cells(matrices)
    expanded=c["cols"]
    assert expanded.dtype==torch.float16 and expanded.shape==(4,c["padded"],64)
    assert expanded.is_contiguous() and expanded.shape[1]%384==0
    scales=expanded[:,:,0].contiguous()
    assert torch.equal(scales[...,None].expand_as(expanded),expanded)
    values={k:c[k] for k in ("dummy","aug","upper")}
    reference={}
    captured={}
    states={}
    native=full._native_kernel
    if persistence:
        from prefix_stride import desc,CASES,variant as dispatch,counts
        assert c["order"].tolist()==desc()
        variants={name:("px_stride_"+name,w,False) for name,(w,_) in CASES.items()}
    else:
        variants={name:("px_ring_"+name,192,small) for name,(_,_,small) in CONFIGS.items()}
    try:
        for name,(symbol,width,compact) in {"base":(STEM,192,False),**variants}.items():
            def variant(s,dev,tag=symbol,small=compact):
                assert s==STEM
                kernel=native(tag,dev)
                if not small:
                    return kernel
                def packed(*args,**opts):
                    assert args[4] is expanded
                    return kernel(*args[:4],scales,*args[5:],**opts)
                return packed
            full._native_kernel=dispatch(native,symbol,width,c["order"]) if persistence else variant
            for t in values.values():
                t.fill_(float("nan"))
            matrices(packet)
            if not reference:
                assert all(torch.isfinite(t).all() for t in values.values())
                reference={k:t.clone() for k,t in values.items()}
            diff={k:int((t!=reference[k]).sum()) for k,t in values.items()}
            print("P800_RING",n,name,diff,flush=True)
            states[name]=dict(binary=sha256(Path(symbol+".xpubin").read_bytes()).hexdigest(),diff=diff)
            if persistence:
                states[name]["grid"]=counts(n,width)
            if not any(diff.values()):
                captured[name]=capture(lambda:matrices(packet))
                assert all(torch.equal(t,reference[k]) for k,t in values.items())
    finally:
        full._native_kernel=native
    times=replay(captured)
    for name,graph in captured.items():
        for t in values.values():
            t.fill_(float("nan"))
        graph.replay()
        assert all(torch.equal(t,reference[k]) for k,t in values.items()),name
    task.with_host()
    check()
    assert torch.equal(ref,held[-1])
    print("P800_RING_US",n,{k:round(t["ms"]*1000,2) for k,t in times.items()},flush=True)
    return dict(timing=times,states=states,load=key_counts(n),exact=sorted(captured))


if __name__=="__main__":
    p=ArgumentParser()
    w=p.add_mutually_exclusive_group(required=True)
    w.add_argument("--generate",type=Path)
    w.add_argument("--output",type=Path)
    a=p.parse_args()
    assert __debug__
    if a.generate:
        generate(a.generate)
    else:
        import torch
        from boundary import configure
        assert not a.output.exists()
        worker=configure()
        doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],blocks={})
        with torch.cuda.stream(torch.cuda.Stream()):
            for n in (8192,16384):
                doc["blocks"][n]=bench(n)
                a.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
