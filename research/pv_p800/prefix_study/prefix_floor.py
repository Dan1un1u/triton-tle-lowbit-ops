"""P1/P2 exposed-cost screens. Every 'drop' kernel has INVALID output.

The full launch geometry, tiles, task ordering, all cross-role events and
per-iteration waits remain. Work is removed only after its buffers have
valid producers, or at a final store. The benchmark reads no probe output.
A timing delta is conditional sensitivity, never attributed cycle count.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
from hashlib import sha256
import os
from prefix_flow import once,STEM

MODES=("qk","pv","matrix","score","mask","vfetch","kfetch","fetch","pshuffle","vpack","drain","pvscore")


def edits(code,name):
    assert name in MODES
    before,sep,code=code.partition("constexpr int event_bank_width = 17;")
    assert sep
    text=code
    if name in ("qk","matrix"):
        text=once(text,"    qk_compact(score_buffer+(step%score_slots)",
                       "    if(step<score_slots || live!=keys) qk_compact(score_buffer+(step%score_slots)")
    if name in ("pv","matrix","pvscore"):
        a="            multiply_pv_with_mass(pv_numerator+part*pv_numerator_bytes,step>=query_parts,"
        b="            if(step<query_parts) multiply_pv_with_mass(pv_numerator+part*pv_numerator_bytes,step>=query_parts,"
        text=once(text,a,b)
    if name in ("score","pvscore"):
        text=once(text,"            prob_compact(dst,ks,part,anchors,causal_tile?",
                         "            if(causal_tile) prob_compact(dst,ks,part,anchors,causal_tile?")
    if name=="mask":
        text=once(text,"                compact_mask(dst,stripe,part);","                __builtin_xpu_xfence();")
    if name in ("vfetch","fetch"):
        text=once(text,"                load_pv_tile(v+(head*cache_stride+pos)*pv_width,keys);",
                       "                if(tile==0) load_pv_tile(v+(head*cache_stride+pos)*pv_width,keys);")
    if name in ("kfetch","fetch"):
        text=once(text,"            dma_rect(load_engine,k_input+slot*keys*width,",
                         "            if(tile<slots) dma_rect(load_engine,k_input+slot*keys*width,")
        text=once(text,"            dma_rect(load_engine,k_scale_base+slot*k_scale_bytes,",
                         "            if(tile<slots) dma_rect(load_engine,k_scale_base+slot*k_scale_bytes,")
    if name=="pshuffle":
        text=once(text,"            shuffle_compact(score_buffer+(step%score_slots)*packed_pitch,",
                  "            if(step<prob_slots || step/query_parts>=history_tiles) shuffle_compact(score_buffer+(step%score_slots)*packed_pitch,")
    if name=="vpack":
        text=once(text,"            pack_pv_tile(tile<history_tiles?keys:tail_live,",
                       "            if(tile<PV_EARLY_V_SLOTS || tile>=history_tiles) pack_pv_tile(tile<history_tiles?keys:tail_live,")
    if name=="drain":
        # All final producer and consumer synchronization is still present.
        a=text.index("            store_split_rows(numerator+")
        b=text.index(";",a)
        text=text[:a]+"            __builtin_xpu_xfence()"+text[b:]
    for x in ("bank_signal<","bank_wait<","__builtin_xpu_xsignal(","__builtin_xpu_xwait("):
        assert code.count(x)==text.count(x)
    return before+sep+once(text,"void "+STEM+"(","void px_drop_"+name+"(")


def generate(root):
    src=(root/(STEM+".xpu")).read_text()
    assert "staged Q touches" in src and "extra DMA buffer" in src
    for k in MODES:
        out=root/("px_drop_"+k+".xpu")
        out.write_text(edits(src,k))


def probe(n):
    from boundary import prepare,capture
    from block_times import replay
    import compact_full as full
    import torch
    groups,check,held,_,_,_=prepare(n,0)
    base=groups["custom"]
    check()
    ref=held[-1].clone()
    ready,matrices=base.known["launch"].stages[:2]
    packet=ready()
    kernels={}
    original=full._native_kernel
    try:
        for k in ("base",*MODES):
            symbol=STEM if k=="base" else "px_drop_"+k
            def override(s,dev,renamed=symbol):
                return original(renamed if s==STEM else s,dev)
            full._native_kernel=override
            kernels[k]=capture(lambda:matrices(packet))
    finally:
        full._native_kernel=original
    estimates=replay(kernels)
    # Refresh all intermediate buffers with the real kernel before any
    # downstream consumer or decision ever sees a diagnostic buffer.
    kernels["base"].replay()
    base.with_host()
    check()
    assert torch.equal(ref,held[-1])
    print("PX_DROP_US",n,{k:round(t["ms"]*1000,1) for k,t in estimates.items()},flush=True)
    return estimates


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--generate",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.generate:
        generate(args.generate)
    else:
        from boundary import configure
        import torch
        assert not args.output.exists()
        doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                 non_numerical=True,blocks={})
        doc["bins"]={stem:sha256(Path(stem+".xpubin").read_bytes()).hexdigest() for stem in
                     [STEM]+["px_drop_"+s for s in MODES]}
        worker=configure()
        with torch.cuda.stream(torch.cuda.Stream()):
            for ctx in (8192,16384):
                doc["blocks"][ctx]=probe(ctx)
                args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
