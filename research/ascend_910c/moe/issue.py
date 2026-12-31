"""Specializations of the routed store. Neither the Cube nor the input layout changes."""

MODES=("fence","steady","stagger","compact")


def delta(src,before,after):
    if src.count(before)!=1:
        raise ValueError("unknown store template "+before[:48])
    return src.replace(before,after)


def groups(store,early=False):
    # Always guard the final token address, including the slow path. No
    # unaligned vector/scalar copies from arbitrary starting expert offsets.
    anchor="    for(int i=0;i<rows;++i){"
    start=store.index(anchor,store.index("    set_atomic_s32();"))
    end=store.index("#elif REDUCE_MODE",start)
    tail=store[start:end]
    stride=4
    unroll=[]
    for i in range(stride):
        unroll.append(f"        const unsigned t{i}=keys[p+{i}];")
    unroll.append("        if((t0|t1|t2|t3)>=32768u)break;")
    for i in range(stride):
        unroll.append(f"""        copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(base)+t{i}*hidden,
                        codes+(p+{i})*width,0,1,32,0,0);""")
    body="    int p=0;\n    for(;p+4<=rows;p+=4){\n"+"\n".join(unroll)+"\n    }\n"
    body+=tail.replace("int i=0;","int i=p;")
    store=store[:start]+body+store[end:]
    if early:
        marker="    // Bound computed once per token"
        store=delta(store,marker,"""    // Warm the lines holding the destination IDs as soon as this tile is known.
    auto *peek=reinterpret_cast<volatile __gm__ int32_t *>(keys);
    (void)peek[0];
    if(rows>32)(void)peek[32];
    (void)peek[rows-1];
"""+marker)
    return store


def compact(ir,store):
    # The two adjacent 256-column panels of each complete bundle share
    # the same 64 routed token IDs. The incomplete last bundle has the old
    # strided assignment and must flush every single panel independently.
    start=ir.index("  func.func @grouped_live_mix_aiv(")
    decl,aiv=ir[:start],ir[start:]
    if (aiv.count("%bundle_complete = arith.cmpi sle, %bundle_end, %9")!=1
            or aiv.count("%bundle_size = arith.constant 16 : i32")!=1
            or aiv.count("%n_panels = arith.constant 2 : i32")!=1):
        raise ValueError("requires adjacent co-resident W512 panels")
    line,=[s for s in decl.splitlines() if "func.func private @flagos_mte3_routed_store(" in s]
    call,=[s for s in aiv.splitlines() if "func.call @flagos_mte3_routed_store(" in s]
    sig="i32, i32, i32)"
    decl=delta(decl,line,delta(line,sig,"i32, i32, i32, i32)"))
    new_call=delta(call,sig,"i32, i32, i32, i32)")
    new_call=delta(new_call,"%16, %live_rows)","%16, %live_rows, %paired_store)")
    aiv=delta(aiv,call,new_call)
    # The old INT32 temporary [114688,180224) and FP32 working array
    # [0,65536) now hold two disjoint in-place FP32 -> INT32 arrays.
    # Wait for release *before the earliest write to either one*.
    release="      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID2>]"
    aiv=delta(aiv,release+"\n","")
    position="      %37 = hivm.hir.pointer_cast(%c0_i64)"
    aiv=delta(aiv,position,release+"""
      %paired_store = arith.extui %bundle_complete : i1 to i32
      %right_plane = arith.trunci %11 : i32 to i1
      %high_ptr = arith.constant 114688 : i64
      %tile_ptr = arith.select %right_plane, %high_ptr, %c0_i64 : i64
      %37 = hivm.hir.pointer_cast(%tile_ptr)""")
    for key in ("38","40"):
        old=f"%{key} = hivm.hir.pointer_cast(%c0_i64)"
        aiv=delta(aiv,old,old.replace("%c0_i64","%tile_ptr"))
    store=delta(store,"int32_t first,int32_t col,int32_t rows)",
                "int32_t first,int32_t col,int32_t rows,int32_t paired)")
    store=delta(store,"auto *codes=reinterpret_cast<__ubuf__ int32_t *>(114688);",
                "auto *codes=reinterpret_cast<__ubuf__ int32_t *>(tile);")
    begin=store.index("    set_atomic_add();")
    end=store.index("#elif REDUCE_MODE",begin)
    old=store[begin:end]
    new="""    // A complete pair writes two 1-KiB rows to adjacent GM destinations.
    // Prior to the second launch only the first UB plane must survive.
    if(paired && !col)return;
    set_atomic_add();
    set_atomic_s32();
    const unsigned bursts=paired?2:1;
    auto *packed=paired?reinterpret_cast<__ubuf__ int32_t *>(0):codes;
    auto *begin=reinterpret_cast<__gm__ int32_t *>(base)-(paired?col:0);
    for(int i=0;i<rows;++i){
        int t=keys[i];
        if(static_cast<unsigned>(t)<32768u)
            copy_ubuf_to_gm(begin+t*hidden,packed+i*width,0,bursts,32,114688/32-32,0);
    }
"""
    return decl+aiv,delta(store,old,new)


def tune(ir,store,mode):
    if mode not in MODES or "set_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);" not in store or (
            "wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);" not in store):
        raise ValueError("require routed conversion completion")
    # The store emits its own V->MTE3 credit *after* converting to int. The
    # first flag, generated before this conversion, has no intervening reader.
    for op in ("set","wait"):
        ir=delta(ir,f"      hivm.hir.{op}_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]\n","")
    if mode=="compact":
        return compact(ir,store)
    if mode in ("steady","stagger"):
        return ir,groups(store,mode=="stagger")
    return ir,store
