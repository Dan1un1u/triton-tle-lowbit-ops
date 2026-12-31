"""Combine two skewed 64-token pairs per TME transaction barrier.

Four data slots, two active barriers (0,2). The last pair can contain a
dummy transaction on the last valid page. K and V release together only
after both TCE/MMA waits and after publication, with the original phase bit.
"""
from generate import replace


def indices(first,n):
    assert n>=1
    last=first+n-1
    produced=[]
    consumed=[]
    for i in range(first,last+2,2):
        produced.extend([(min(last,i),max(first,i-1)),(min(last,i+1),min(last,i))])
    assert len(produced)%2==0
    assert all(first<=x<=last and first<=y<=last for x,y in produced)
    slots=[None]*4
    start=0
    for j in range(n+1):
        if not j%2:
            assert start==j%4
            assert slots[start:start+2]==[None,None]
            slots[start:start+2]=[j,j+1]
        assert slots[j%4]==j
        k,v=produced[j]
        consumed.append((k if j<n else None,v if j>0 else None))
        if j%2 or j==n:
            slots[start:start+2]=[None,None]
            start=(start+2)%4
    assert slots==[None]*4
    assert [k for k,_ in consumed[:-1]]==list(range(first,first+n))
    assert [v for _,v in consumed[1:]]==list(range(first,first+n))


def check():
    for n in range(1,513):
        indices(1,n)


def group(s,mu,flag):
    assert flag in ("duo","duov","duoz","duou")
    assert "stage * 80;" in s and "KStage * 80," in s
    assert "#define FLAGOS_KEY_STAGES 4" in mu and "#define FLAGOS_VALUE_STAGES 4" in mu
    check()
    mu=replace(mu,"= CollectiveMainloop::TmeTransactionBytesK + CollectiveMainloop::TmeTransactionBytesV;",
               "= 2 * (CollectiveMainloop::TmeTransactionBytesK + CollectiveMainloop::TmeTransactionBytesV);")
    i=s.index("      static_assert(KStage==VStage);")
    j=s.index("        ++page_index;\n      }",i)+len("        ++page_index;\n      }")
    load="""      static_assert(KStage==4 && VStage==4);
      const int first=page_index;
      int last=first+fusion_tile_count-1;
      if(fusion_tile_count<=0) return;
      const int kv_head=get<2>(blk_coord);
      const int lane=threadIdx.x & (NumThreadsPerWarp-1);
      auto scales = [&](int page){
        return reinterpret_cast<float2 const*>(params.k_scale+page*params.scale_page_stride+kv_head*64)[lane];
      };
      auto put = [&](int slot,float2 value){
        float* target=shared_storage.smem_k_scale.data()+slot*80;
        reinterpret_cast<float2*>(target)[(lane>>2)*5+(lane&3)]=value;
      };
      for(int page=first;page<=last+1;page+=2) {
        int a=min(last,page), b=min(last,page+1);
        int u=max(first,page-1), v=min(last,page);
        float2 sc0=scales(a), sc1=scales(b);
        asm volatile("" ::: "memory");
        pipeline_k.producer_acquire(pipe_state_k);
        const int slot=pipe_state_k.index();
        put(slot,sc0); put(slot+1,sc1);
#if defined(FLAGOS_K_SCALE_BLOCK_FENCE)
        __threadfence_block();
#endif
        __syncwarp();
        uint32_t bar_id=pipeline_k.producer_get_barrier_id(pipe_state_k);
"""
    copies={"A":("K","a","slot"),"B":("K","b","slot+1"),
            "U":("V","u","slot"),"V":("V","v","slot+1")}
    for op in {"duo":"AUBV","duov":"UAVB","duoz":"ABUV","duou":"AUBV"}[flag]:
        t,p,g=copies[op]
        load+=f"        copy(params.tme_{t}.with(bar_id), t{t}g{t}(_,_,_,{p}), t{t}s{t}(_,_,_,{g}));\n"
    s=s[:i]+load+"""        ++pipe_state_k;
        ++pipe_state_k;
      }"""+s[j:]
    s=replace(s,"    // The first page","""#if !defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN) || defined(FLAGOS_KEEP_K_UNTIL_SCORES_READY)
#error Grouped consumption requires late K release
#endif
    auto group_state=smem_pipe_k_read;
    // The first page""")
    old="#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)\n      pipeline_k.consumer_release(smem_pipe_k_read);"
    a=s.index("    auto advance =")
    b=s.index("    // Finish the last probability",a)
    first=replace(s[:a],old,"#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)")
    middle=replace(s[a:b],old,"""#if defined(FLAGOS_KEEP_K_UNTIL_P_WRITTEN)
      if (smem_pipe_k_read.index() & 1) {
        pipeline_k.consumer_release(group_state);
        ++group_state; ++group_state;
      }""")
    last=replace(s[b:],"pipeline_k.consumer_release(smem_pipe_k_read);","pipeline_k.consumer_release(group_state);")
    s=first+middle+last
    a=s.index("    auto advance =")
    s=s[:a]+replace(s[a:],"pipeline_k.consumer_wait(smem_pipe_k_read);",
                    "if (!(smem_pipe_k_read.index() & 1)) pipeline_k.consumer_wait(group_state);",2)
    if flag=="duou":
        s=replace(s,"    for (; tile < unmasked; ++tile) {","#pragma unroll 2\n    for (; tile < unmasked; ++tile) {")
    return s,mu


if __name__=="__main__":
    check()
    print("All grouped page indices and slot lifetimes checked for 1..512 pages.")
