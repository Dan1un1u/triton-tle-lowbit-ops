"""Short task entry / exit scheduling. Keep the 384-key numerical contract."""
from pathlib import Path
import json
import argparse
from hashlib import sha256
import os

STEM="p800_critical_early_kv"
VARIANTS=("q","o","qo","qm","qom")


def once(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)


def specialize(code,plan):
    if plan=="base":
        return code
    assert plan in VARIANTS
    if "q" in plan:
        start=code.index("        for (int part=0; part<query_parts; ++part) {\n            dma_rect(load_engine,q_input")
        stop=code.index("        dma_rect(load_engine,packed_q_scale",start)
        # No score can be issued before the coordinator publishes event 4.
        code=code[:start]+'''        // The score ring is unoccupied until the first QK, signalled below.
        // K and V prefetch keep their original SRAM slots.
        static_assert(query_parts*rows*width<=packed_pitch,"staged Q touches next slot");
        dma_rect(load_engine,score_buffer,reinterpret_cast<uint64_t>(q+block*rows*width),
                 width,query_parts*rows,4);
        __builtin_xpu_xfence();
        pack_int8(q_l1w,score_buffer,query_parts*rows,2);
'''+code[stop:]
    if "m" in plan:
        # half_key, half_negative, zeros and ones are fixed across tasks of
        # the SAME persistent cluster. State in SRAM survives between tasks.
        code=once(code,'''_global_ptr_ const uint16_t* positions) {
    dma_rect(load_engine,half_key''','''_global_ptr_ const uint16_t* positions,bool reuse) {
    if(reuse) {
        dma_rect(load_engine,half_positions,reinterpret_cast<uint64_t>(positions),
                 query_parts*rows*sizeof(uint16_t),1,1);
        __builtin_xpu_xfence();
        return;
    }
    dma_rect(load_engine,half_key''')
        code=once(code,"value_factor, int task, int role) {","value_factor, int task, int role, bool ready) {")
        code=once(code,"init_compact_mask(mask_columns,query_position+block*rows);",
                  "init_compact_mask(mask_columns,query_position+block*rows,ready);")
        code=once(code,"    for(int position=cluster;","    bool have_mask=false;\n    for(int position=cluster;")
        assert code.count("gain_table,task,role);")==0
        assert code.count("value_factor,task,role);")==3
        code=code.replace("value_factor,task,role);","value_factor,task,role,have_mask);")
        code=once(code,"role,have_mask);\n        }\n    }\n}","role,have_mask);\n        }\n        have_mask = tile_limit==0;\n    }\n}")
    if "o" in plan:
        i=code.index("__device__ inline void store_split_rows(")
        j=code.index("__device__ inline void shuffle_compact",i)
        body=code[i:j]
        body=once(body,"int src) {","int src,int temp) {")
        body=body.replace("output_scratch","temp")
        # Reuse buffer i-2 only after a fence on i-1. The transpose on the
        # independent buffer does not depend on the previous DMAO.
        body=once(body,"    lock(store_engine);","    __builtin_xpu_xfence();\n    lock(store_engine);")
        body=once(body,"    unlock(store_engine);\n    __builtin_xpu_xfence();","    unlock(store_engine);")
        code=code[:i]+body+code[j:]
        code=once(code,"pv_numerator+part*pv_numerator_bytes);\n        }",
                  """pv_numerator+part*pv_numerator_bytes,output_scratch+(part&1)*pv_numerator_bytes);
        }
        static_assert(output_scratch+2*pv_numerator_bytes<=persistent_table_input,
                      "extra DMA buffer overlaps exponent table");
        __builtin_xpu_xfence();""")
    return code


def generate(folder):
    source=(folder/(STEM+".xpu")).read_text()
    for plan in VARIANTS:
        symbol="px_flow_"+plan
        data=once(specialize(source,plan),"void "+STEM+"(","void "+symbol+"(")
        (folder/(symbol+".xpu")).write_text(data)


def bench(ctx):
    from boundary import prepare,capture
    from block_times import replay
    import compact_full as full
    import torch
    # All variants write to the exact same addresses. Every capture is
    # executed with identical precomputed Q/K/V, positions and shifts.
    graphs,audit,held,_,verify,meta=prepare(ctx,0)
    task=graphs["custom"]
    launch=task.known["launch"]
    ready,matrices,changes,_,norm=launch.stages
    packet=ready()
    ref=held[-1].clone()
    original=full._native_kernel
    snapshots={}
    graphs={}
    records={}
    try:
        for plan in ("base",*VARIANTS):
            sym=STEM if plan=="base" else "px_flow_"+plan
            def use(symbol,device):
                return original(sym if symbol==STEM else symbol,device)
            full._native_kernel=use
            # Include denominator, numerators and peak checks, not only the
            # normalized BF16 output.
            import inspect
            states={k:v for k,v in inspect.getclosurevars(matrices).nonlocals.items()
                    if k in ("dummy","aug","upper") and isinstance(v,torch.Tensor)}
            assert len(states)==3,states.keys()
            for x in states.values():
                x.fill_(float("nan"))
            matrices(packet)
            if plan=="base":
                snapshots={k:t.clone() for k,t in states.items()}
                assert all(torch.isfinite(t).all() for t in states.values())
            deltas={k:int((x!=snapshots[k]).sum()) for k,x in states.items()}
            records[plan]={"deltas":deltas,"binary":sha256(Path(sym+".xpubin").read_bytes()).hexdigest()}
            print("PX_FLOW",ctx,plan,deltas,flush=True)
            if not any(deltas.values()):
                graphs[plan]=capture(lambda:matrices(packet))
                assert all(torch.equal(t,snapshots[k]) for k,t in states.items())
        times=replay(graphs)
        for plan,g in graphs.items():
            g.replay()
            assert all(torch.equal(t,snapshots[k]) for k,t in states.items()),plan
        task.with_host()
        audit()
        assert torch.equal(held[-1],ref)
        print("PX_FLOW_US",ctx,{k:round(t["ms"]*1000,2) for k,t in times.items()},flush=True)
        return dict(timing=times,states=records)
    finally:
        full._native_kernel=original


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.generate:
        generate(args.generate)
    else:
        from boundary import configure
        import torch
        assert not args.output.exists()
        doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],blocks={})
        worker=configure()
        with torch.cuda.stream(torch.cuda.Stream()):
            for n in [8192,16384]:
                doc["blocks"][n]=bench(n)
                args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
