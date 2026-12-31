"""Specialise only the output column count of the pinned mixed Down kernel."""
import argparse
import hashlib
import json
from pathlib import Path

PINS = {
    "half.mlir": "4e4fb6a9d4082e397f8e6310b8a59a7f7a7e937be8e0f72ba5ce22cbc93b30e2",
    "half-fixpipe.bc": "2c58760255d388303c7904e0e91dee96b21d173ecb85c7b10a68a6f78bff842a",
    "route_store.cce": "109aca6576d1f85ba7301fd2927b32f4a3b6120996cc9ce90dd7d8398b6ef605",
    "route_fast.cce": "30a1038cbabad40dff9a1e9a292c48f15cb16c29d10fb8f1717199fbf8a796cb",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(text, before, after):
    if text.count(before) != 1:
        raise ValueError(before)
    return text.replace(before, after)


def specialize(ir, width):
    if width % 256 or width <= 0 or width > 2048:
        raise ValueError(width)
    if width == 2048:
        return ir
    # Keep the original expert stride for weights (8 panels) and channel
    # scales (2048). Each launch uses a storage-offset view into these two
    # arrays. The output and int32 atomics use a separate dense W-column view.
    for value, total in (("6", "5"), ("9", "8")):
        prefix = f"%{value} = arith.muli %{total}, "
        ir = one(ir, prefix + "%c8_i32 : i32",
                 f"%n_panels = arith.constant {width//256} : i32\n    "
                 + prefix + "%n_panels : i32")
    assert "%19 = arith.muli %10, %c8_i32" in ir
    assert "%30 = arith.muli %13, %c2048_i32" in ir
    return ir


def native_weight(ir, layout):
    """Read the existing int8 NZ allocation directly into the weight banks.

    Each 32-column slab consists of 384 groups of 32 consecutive bytes.
    For a K=128 slice, read eight 4-KiB stripes at a pitch of 12 KiB.
    Alternatively, transfer all 96 KiB on the first iteration and address
    the slices within L1. Use the ordinary (not pretransposed) B operand.
    """
    if layout=="packed":
        return ir
    if layout not in ("nz-strided","nz-bulk"):
        raise ValueError(layout)
    bulk=layout=="nz-bulk"
    start=ir.index("        %37 = arith.addi %21, %arg17 : i32")
    end=ir.index("        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]",start)
    old=ir[start:end]
    assert old.count("@nd2nz_int8_t(")==1 and "%weight_base" in old
    L1="#hivm.address_space<cbuf>"
    GM="#hivm.address_space<gm>"
    # Keep the expert stride unchanged. %21 is 3 times the full N panel
    # index. The caller applies the offset of the first logical output column.
    base="""        %nz_step = arith.constant 4096 : i32
        %nz_in_panel = arith.muli %arg17, %nz_step : i32
        %nz_panel = arith.muli %21, %c32768_i32 : i32
        %nz_zero = arith.cmpi eq, %arg17, %c0_i32 : i32
"""
    if bulk:
        shape="98304"
        rank="?"
        pitch="1"
        descriptor="sizes: [98304], strides: [1]"
        src="%nz_panel"
        predicate="%nz_once"
        position="""        %nz_once = arith.andi %weight_needs_load, %nz_zero : i1
        %nz_inner_index = arith.index_cast %nz_in_panel : i32 to index
        %weight_scratch = arith.addi %weight_base, %c0_i64 : i64
"""
        physical=f"memref<8x8x16x32xi8, strided<[12288, 512, 32, 1], offset: ?>, {L1}>"
        operand=(f"        %40 = memref.reinterpret_cast %nz_buf to offset: [%nz_inner_index], "
                 f"sizes: [8, 8, 16, 32], strides: [12288, 512, 32, 1] : "
                 f"memref<98304xi8, {L1}> to {physical}")
    else:
        shape="8x4096"
        rank="?x?"
        pitch="12288, 1"
        descriptor="sizes: [8, 4096], strides: [12288, 1]"
        src="%nz_gm"
        predicate="%weight_needs_load"
        position="""        %nz_gm = arith.addi %nz_panel, %nz_in_panel : i32
        %weight_k_offset = arith.muli %arg17, %c32768_i32 : i32
        %weight_k_i64 = arith.extui %weight_k_offset : i32 to i64
        %weight_scratch = arith.addi %weight_base, %weight_k_i64 : i64
"""
        physical=f"memref<8x8x16x32xi8, {L1}>"
        operand=f"        %40 = hivm.hir.pointer_cast(%weight_scratch) : {physical}"
    fn="load_gm_to_cbuf_1d_int8_t" if bulk else "load_gm_to_cbuf_2d_int8_t"
    stride="?" if bulk else "?, ?"
    a=f"memref<{shape}xi8, strided<[{pitch}], offset: ?>, {GM}>"
    b=f"memref<{shape}xi8, {L1}>"
    gm=f"memref<{rank}xi8, strided<[{stride}], offset: ?>, {GM}>"
    cb=f"memref<{rank}xi8, strided<[{stride}], offset: ?>, {L1}>"
    args=f"({gm}, {cb}, i32)"
    body=base+position+f"""        %nz_start = arith.index_cast {src} : i32 to index
        %nz_weight = memref.reinterpret_cast %arg4 to offset: [%nz_start], {descriptor} : memref<?xi8, {GM}> to {a}
        %nz_buf = hivm.hir.pointer_cast(%weight_scratch) : {b}
{operand}
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
        scf.if {predicate} {{
          %cast_9 = memref.cast %nz_weight : {a} to {gm}
          %cast_10 = memref.cast %nz_buf : {b} to {cb}
          func.call @{fn}(%cast_9, %cast_10, %c0_i32) : {args} -> ()
        }}
"""
    ir=one(ir,old,body)
    ir=one(ir,f"%cast_12 = memref.cast %40 : memref<4x16x16x32xi8, {L1}>",
           f"%cast_12 = memref.cast %40 : {physical}")
    decl="  func.func private @nd2nz_int8_t("
    attrs="attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}"
    ir=one(ir,decl,f"  func.func private @{fn}{args} {attrs}\n"+decl)
    assert ir.count("@mma_tile_int8_t_to_int32_t_tb(")==2
    # This hook fixes the K/N sizes, waits and posts from the measured kernel.
    signature=("%41, %17, %c128, %c256, %cast_13, %c0_i64, %c1_i64, "
               "%c1_i64, %c2_i64, %31, %c-1_i64, %c-1_i64, %c0_i8)")
    if ir.count(signature)!=1:
        raise ValueError("expected the 128x256, three step producer ABI")
    for op in ("set","wait"):
        key=f"    hivm.hir.{op}_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]"
        if op=="wait":
            key="\n"+key
        reserve="".join(f"    hivm.hir.{op}_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID{i}>]\n"
                        for i in (0,1))
        ir=one(ir,key,("\n" if op=="wait" else "")+reserve+key.lstrip("\n"))
    return ir.replace("@mma_tile_int8_t_to_int32_t_tb(","@flagos_mma_nz(")


def vector(src, width):
    # Region = 688 rows, last region = 432. Both must have no partial groups.
    rows = max(k for k in (4, 8, 16) if width * k <= 8192)
    assert 688 % rows == 432 % rows == 0
    prefix = src.split('extern "C" __global__ [aicore] void route_restore_4(', 1)[0]
    prefix = one(prefix, "int hidden=2048", f"int hidden={width}")
    prefix = one(prefix, "Width==2 || Width==4", "Width * hidden <= 8192")
    prefix = one(prefix, "factor,32,1,1,8,8", "factor,hidden/64,1,1,8,8")
    return prefix + f'''
extern "C" __global__ [aicore] void moe_decode_rows_{width}(
        __gm__ int32_t *src, __gm__ float *inv, __gm__ __bf16 *dest){{
    restore<{rows}>(src, inv, dest);
}}
'''


def full_k(ir):
    """One [rows,384] ND->NZ read, three unchanged K=128 Cube calls.

    The first K-iteration owns L1[0,49152). Other iterations refer to
    16-KiB slices of this one allocation. Move the weight cache to [49152,
    147456). The inherited flag ordering protects the full region.
    """
    start=ir.index("        %32 = arith.muli %arg17, %c128_i32")
    end=ir.index("        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]",start)
    text=ir[start:end]
    # Source begins at the aligned expert-row address on every iteration.
    text=one(text,"%32 = arith.muli %arg17, %c128_i32 : i32","%32 = arith.constant 0 : i32")
    # Gapped tail rows are explicitly initialized, including the last 16-row group.
    for before,after in [("128x128xi8","128x384xi8"),("?x128xi8","?x384xi8"),
                         ("sizes: [128, 128]","sizes: [128, 384]"),("[%17, 128]","[%17, 384]"),
                         ("4x8x16x32xi8","12x8x16x32xi8"),("4x?x16x32xi8","12x?x16x32xi8"),
                         ("[4, %36, 16, 32]","[12, %36, 16, 32]"),
                         ("memref<16384xi8","memref<49152xi8")]:
        assert before in text, before
        text=text.replace(before,after)
    text=text.replace("%35","%all_k")
    flag="        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]\n"
    text=one(text,flag,"")
    text=one(text,"        scf.if %18 {",flag+"""        %input_first = arith.cmpi eq, %arg17, %c0_i32 : i32
        scf.if %input_first {
        scf.if %18 {""")
    text+="""        }
        %offset_k_i64 = arith.extui %arg17 : i32 to i64
        %offset_k = arith.muli %offset_k_i64, %c16384_i64 : i64
        %35 = hivm.hir.pointer_cast(%offset_k) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
"""
    ir=ir[:start]+text+ir[end:]
    return one(ir,"%weight_scratch = arith.addi %c16384_i64,",
               "%slab_k = arith.constant 49152 : i64\n        %weight_scratch = arith.addi %slab_k,")


def packed_input(ir,bundle=4,whole=False):
    if bundle not in (1,2,4,8,16,32):
        raise ValueError(bundle)
    key="%bundle_size = arith.constant 4 : i32"
    assert ir.count(key)==2
    ir=ir.replace(key,f"%bundle_size = arith.constant {bundle} : i32")
    return full_k(ir) if whole else ir


def pipeline_store(ir, epilogue):
    """Move the producer wait from the GM read to the final int conversion.

    The pinned AIV IR puts half inputs and working FP32 data below byte
    106496. Only the separate [114688,180224) INT32 output must survive MTE3.
    V->MTE2 protects input/scale/float reuse. MTE3->V protects the atomics.
    Leave Cube/Vector synchronization and the order of both matrix ops alone.
    """
    first="hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]"
    last=first.replace(".set_",".wait_")
    assert ir.count(first)==ir.count(last)==2
    assert "int32_t *>(114688)" in epilogue
    done="hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID2>]"
    ready="hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID2>]"
    take=done.replace(".set_",".wait_")
    need=ready.replace(".set_",".wait_")
    ir=ir.replace(first,done+"\n    "+ready,1)
    ir=ir.replace(last,need,1)
    ir=one(ir,first,done)
    ir=one(ir,last,take+"\n    "+need)
    store="      func.call @flagos_mte3_routed_store("
    ir=one(ir,store,"      "+ready+"\n      "+take+"\n      hivm.hir.pipe_barrier[<PIPE_V>]\n"+store)
    # Reset mode immediately after issuing the last atomic store. The
    # post-call flag, including on an empty subtile, guards actual completion.
    epilogue=one(epilogue,"    pipe_barrier(PIPE_MTE3);\n    set_atomic_none();",
                 "    set_atomic_none();")
    return ir,epilogue


def paired_panels(ir, reuse, panels=2):
    """Change the two N panels of a 512-wide column to adjacent tasks.

    Per-Cube storage: X [0,48 KiB), W0 [48,144 KiB), W1 [144,240 KiB).
    Three independent 128-deep input banks retain the original load pattern.
    Matching panel tags guard every skip. A short final bundle may assign
    unrelated rows to the same core, so task parity alone is insufficient.
    """
    # A W256 tail uses just the left bank; keep identical dependency flags.
    assert panels in (1,2,4) and ir.count(f"%n_panels = arith.constant {panels} : i32")==2
    for r,c,n in (("7","8","5"),("10","11","8")):
        ir=one(ir, f"%{r} = arith.remsi %bundle_tile, %{n} : i32",
               f"%{r} = arith.divsi %bundle_tile, %n_panels : i32")
        ir=one(ir, f"%{c} = arith.divsi %bundle_tile, %{n} : i32",
               f"%{c} = arith.remsi %bundle_tile, %n_panels : i32")
    ir=one(ir,"%final_weight_key = scf.for", "%pair_result:3 = scf.for")
    ir=one(ir,"iter_args(%previous_weight_key = %empty_weight_key) -> (i32) : i32 {",
           "iter_args(%key_a = %empty_weight_key, %key_b = %empty_weight_key, "
           "%last_row = %empty_weight_key) -> (i32, i32, i32) : i32 {")
    ir=one(ir,"      %weight_needs_load =", """      %panel_left = arith.cmpi eq, %8, %c0_i32 : i32
      %previous_weight_key = arith.select %panel_left, %key_a, %key_b : i32
      %updated_left = arith.select %panel_left, %21, %key_a : i32
      %updated_right = arith.select %panel_left, %key_b, %21 : i32
      %pair_left = arith.constant 49152 : i64
      %pair_right = arith.constant 147456 : i64
      %weight_base = arith.select %panel_left, %pair_left, %pair_right : i64
      %input_changed = arith.cmpi ne, %last_row, %7 : i32
      %weight_needs_load =""")
    ir=one(ir,"scf.yield %21 : i32","scf.yield %updated_left, %updated_right, %7 : i32, i32, i32")
    ir=one(ir,"%weight_scratch = arith.addi %c16384_i64,",
           "%weight_scratch = arith.addi %weight_base,")
    ir=one(ir,"%35 = hivm.hir.pointer_cast(%c0_i64)", """%slot_i64 = arith.extui %arg17 : i32 to i64
        %input_k_addr = arith.muli %slot_i64, %c16384_i64 : i64
        %35 = hivm.hir.pointer_cast(%input_k_addr)""")
    # Keep all producer/consumer events. Only the GM transaction is skipped.
    wait="        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]\n"
    ir=one(ir,wait,"")
    head="        scf.if %18 {"
    ir=one(ir,head,wait+("        scf.if %input_changed {\n" if reuse else "")+head)
    done="        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]"
    if reuse:
        ir=one(ir,done,"        }\n"+done)
    return ir


def four_panels(ir):
    """One 1024-column issue with four B tags, still 512-column output planes.

    The shell is the existing 128x256 producer. Hold only a single 48 KiB
    activation, then 4 x 96 KiB for B (end offset 432 KiB). A bank can
    retain its own expert across an incomplete scheduling wave.
    """
    if ir.count("%n_panels = arith.constant 4 : i32")!=2:
        raise ValueError("four 256-column tiles required")
    ir=paired_panels(ir,True,panels=4)
    ir=one(ir,"%pair_result:3 = scf.for","%pair_result:5 = scf.for")
    ir=one(ir,"%last_row = %empty_weight_key) -> (i32, i32, i32)",
           "%key_c = %empty_weight_key, %key_d = %empty_weight_key, "
           "%last_row = %empty_weight_key) -> (i32, i32, i32, i32, i32)")
    start=ir.index("      %panel_left =")
    end=ir.index("      %input_changed =",start)
    assert ir.count("%panel_left =")==1 and "%updated_right" in ir[start:end]
    code="""      %bank1 = arith.constant 1 : i32
      %bank2 = arith.constant 2 : i32
      %bank3 = arith.constant 3 : i32
      %is_a = arith.cmpi eq, %8, %c0_i32 : i32
      %is_b = arith.cmpi eq, %8, %bank1 : i32
      %is_c = arith.cmpi eq, %8, %bank2 : i32
      %is_d = arith.cmpi eq, %8, %bank3 : i32
      %tag_a = arith.select %is_a, %21, %key_a : i32
      %tag_b = arith.select %is_b, %21, %key_b : i32
      %tag_c = arith.select %is_c, %21, %key_c : i32
      %tag_d = arith.select %is_d, %21, %key_d : i32
      %old_left = arith.select %is_a, %key_a, %key_b : i32
      %old_right = arith.select %is_c, %key_c, %key_d : i32
      %first_pair = arith.cmpi slt, %8, %bank2 : i32
      %previous_weight_key = arith.select %first_pair, %old_left, %old_right : i32
      %bank_start = arith.constant 49152 : i64
      %bank_size = arith.constant 98304 : i64
      %bank_index = arith.extui %8 : i32 to i64
      %bank_offset = arith.muli %bank_index, %bank_size : i64
      %weight_base = arith.addi %bank_start, %bank_offset : i64
"""
    ir=ir[:start]+code+ir[end:]
    return one(ir,"scf.yield %updated_left, %updated_right, %7 : i32, i32, i32",
               "scf.yield %tag_a, %tag_b, %tag_c, %tag_d, %7 : i32, i32, i32, i32, i32")


def wide_store(src):
    """Two dense [32768,512] planes. Keep the original row pitch and atomics."""
    src=one(src,"int hidden=2048","int hidden=512")
    return one(src,"auto *base=dest->aligned+dest->offset+col;",
               "auto *base=dest->aligned+dest->offset+(col/hidden)*32768*hidden+col%hidden;")


def contiguous_panels(ir, whole_rows):
    """Keep consecutive expert rows on a core, including the partial wave.

    The physical loop counter is unchanged, except for rounding a core's
    quota to a full pair when whole_rows is requested. Keep it for the
    inherited scratch-buffer addresses. Only the logical mapping changes.
    """
    units=2 if whole_rows else 1
    for core,rows,total,result in ((4,5,6,7),(7,8,9,10)):
        head=f"scf.for %arg16 = %{core} to %{total} step %arg13"
        offset=ir.index(head)
        first=ir.rindex("\n",0,offset)+1
        start=ir.index("      %bundle_size = ",offset)
        end=ir.index(f"      %{result} = arith.divsi %bundle_tile",start)
        length=rows if whole_rows else total
        setup=f"""    %unit = arith.constant {units} : i32
    %blocks = arith.divsi %{length}, %arg13 : i32
    %left = arith.remsi %{length}, %arg13 : i32
    %long = arith.cmpi slt, %{core}, %left : i32
    %skip = arith.select %long, %{core}, %left : i32
    %prefix = arith.muli %{core}, %blocks : i32
    %group_begin = arith.addi %prefix, %skip : i32
    %task_begin = arith.muli %group_begin, %unit : i32
"""
        loop=ir[first:start]
        if whole_rows:
            setup+=f"""    %extra = arith.extui %long : i1 to i32
    %owned = arith.addi %blocks, %extra : i32
    %local_tasks = arith.muli %owned, %unit : i32
    %loop_limit = arith.muli %local_tasks, %arg13 : i32
"""
            loop=one(loop,head,head.replace(f"to %{total}","to %loop_limit"))
        ir=ir[:first]+setup+loop+"""      %iteration = arith.divsi %arg16, %arg13 : i32
      %bundle_tile = arith.addi %task_begin, %iteration : i32
"""+ir[end:]
    return ir


def routed_pitch(epilogue, mode):
    """Emit two rows as one 2-D atomic copy. The destination gap is in 32 B units.

    Scales, shared exponents and integer rounding are unchanged. The logical
    output width (512) differs from the contiguous row payload (256).
    """
    if mode=="plain":
        return epilogue
    if mode not in ("two32","one64","two64"):
        raise ValueError(mode)
    start=epilogue.index("    for(int i=0;i<rows;++i){",epilogue.index("    set_atomic_s32();"))
    end=epilogue.index("#elif REDUCE_MODE",start)
    assert epilogue[start:end].count("copy_ubuf_to_gm(")==1
    stride=mode!="one64"
    wide=mode!="two32"
    def single(idx,key):
        return f"""if({key}<32768u)
            copy_ubuf_to_gm(out+{key}*hidden,codes+({idx})*width,0,1,32,0,0);"""
    prelude="""
    static_assert(hidden==512 && width==256);
    auto *out=reinterpret_cast<__gm__ int32_t *>(base);
    int i=0;
"""
    align="""
    // Both the index allocator and col.mlir pass a 32-byte aligned base.
    if((route_ids->offset+first)&1) {
        const unsigned z=keys[0];
        @single@
        i=1;
    }
""".replace("@single@",single("0","z")) if wide else ""
    fetch="""
        auto packed=*reinterpret_cast<__gm__ uint64_t *>(keys+i);
        const unsigned a=static_cast<unsigned>(packed);
        const unsigned b=static_cast<unsigned>(packed>>32);""" if wide else """
        const unsigned a=keys[i],b=keys[i+1];"""
    merged="""
        const unsigned gap=b-a;
        if(a<32768u && b<32768u && gap-1u<1024u){
            copy_ubuf_to_gm(out+a*hidden,codes+i*width,0,2,32,0,gap*64u-32u);
            continue;
        }""" if stride else ""
    code=prelude+align+"""
    for(;i+1<rows;i+=2){"""+fetch+merged+"""
        """+single("i","a")+"""
        """+single("i+1","b")+"""
    }
    if(i<rows){
        const unsigned z=keys[i];
        """+single("i","z")+"""
    }
"""
    return epilogue[:start]+code+epilogue[end:]


def routed_unroll(epilogue, count):
    if count==1:
        return epilogue
    if count not in (2,4,8):
        raise ValueError(count)
    start="    set_atomic_s32();\n    for(int i=0;i<rows;++i){"
    return one(epilogue,start,start.replace("    for(",f"#pragma unroll {count}\n    for("))


LOAD_MODES=("keep","panel","panelkeep","whole","wholekeep","tiles","tileskeep")


def load_code(data,mode):
    if mode.startswith("tiles"):
        data+=Path(__file__).with_name("nz_tiles.cce").read_bytes()
        mode=mode.replace("tiles","whole")
    return f"#define LOAD_POLICY {LOAD_MODES.index(mode)+1}\n".encode()+data


def bulk_activation(text):
    """One full-K ND2NZ DMA into exactly the previous three 16 KiB banks."""
    start=text.index("        %32 = arith.muli %arg17, %c128_i32")
    stop=text.index("        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]",start)
    area=text[start:stop]
    area=one(area,"%32 = arith.muli %arg17, %c128_i32 : i32","%32 = arith.constant 0 : i32")
    # Unchanged user view %35 remains the 128-deep K slice used by MMA.
    line,=[x for x in area.splitlines() if "%35 = hivm.hir.pointer_cast" in x]
    area=one(area,line,line.replace("%input_k_addr","%c0_i64"))
    area=area.replace("%35","%x_all_k")
    for before,after in (("128x128xi8","128x384xi8"),("?x128xi8","?x384xi8"),
                         ("sizes: [128, 128]","sizes: [128, 384]"),("[%17, 128]","[%17, 384]"),
                         ("4x8x16x32xi8","12x8x16x32xi8"),("4x?x16x32xi8","12x?x16x32xi8"),
                         ("[4, %36, 16, 32]","[12, %36, 16, 32]"),("memref<16384xi8","memref<49152xi8")):
        if before not in area:
            raise ValueError("expected activation view "+before)
        area=area.replace(before,after)
    area=one(area,"        scf.if %input_changed {",
             "        %load_all = arith.andi %input_changed, %load_first : i1\n        scf.if %load_all {")
    return text[:start]+area+line+"\n"+text[stop:]


def load_schedule(ir,mode):
    """Protect each of the three disjoint K tiles against in-flight readers."""
    if mode not in LOAD_MODES or "%nz_once =" not in ir:
        raise ValueError("requires the resident direct producer")
    text=one(ir,"        %slot_i64 = arith.extui",
             "        %need_a = arith.extui %input_changed : i1 to i64\n        %slot_i64 = arith.extui")
    text=one(text,"%c2_i64, %31, %c-1_i64, %c-1_i64, %c0_i8)",
             "%c2_i64, %31, %slot_i64, %need_a, %c0_i8)")
    if mode=="keep":
        return text
    loop="      scf.for %arg17 = %c0_i32 to %c3_i32 step %c1_i32  : i32 {"
    take="hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID{}>]"
    ready="hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID{}>]"
    text=one(text,"\n        "+take.format(1)+"\n","\n")
    text=one(text,loop,"      "+take.format(1)+"\n"+loop+
             "\n        %load_first = arith.cmpi eq, %arg17, %c0_i32 : i32")
    def initial(event):
        item=event.format(2 if event==take else 1)
        return "        scf.if %load_first {\n          "+item+"\n        }"
    text=one(text,"        "+take.format(2),initial(take))
    text=one(text,"        "+ready.format(1),initial(ready))
    whole=mode.startswith(("whole","tiles"))
    if whole:
        text=bulk_activation(text)
    if mode.startswith("tiles"):
        if text.count("@nd2nz_int8_t(")!=2 or text.count("@nd2nz_int8_t(%cast_6, %cast_7)")!=1:
            raise ValueError("unexpected full activation load")
        text=text.replace("@nd2nz_int8_t(","@flagos_s8_tiles(")
    # No ready event can be posted twice without a matching receipt. Panel
    # release credits are returned once, after the last use in nz_load.cce.
    post="        scf.if %load_first {\n          "+ready.format(0)+"\n        }"
    if not whole:
        post+=" else {\n          %load_next = arith.cmpi eq, %arg17, %c1_i32 : i32\n"
        post+="          scf.if %load_next {\n            "+ready.format(2)+"\n"
        post+="          } else {\n            "+ready.format(3)+"\n          }\n        }"
    return one(text,"        "+ready.format(0),post)


CC_MODES=("serial","inside","across","rows","reverse")


def split_cube(ir,mode):
    """Keep one full GM plane. Pass the L1 weight base into the split writeout."""
    if mode not in CC_MODES or "%nz_once =" not in ir or "%weight_base =" not in ir:
        raise ValueError("requires resident bulk NZ panels")
    text=one(ir,"%c2_i64, %31, %c-1_i64","%c2_i64, %slot_i64, %c-1_i64")
    text=one(text,"@flagos_down_deq_f16(%cast, %cast_3, %c0_i64,",
             "@flagos_down_deq_split(%cast, %cast_3, %weight_base,")
    text=one(text,"func.func private @flagos_down_deq_f16(","func.func private @flagos_down_deq_split(")
    if mode in ("across","rows","reverse"):
        credit="hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]"
        get=credit.replace(".set_",".wait_")
        credit2=credit.replace("ID0","ID1")
        get2=get.replace("ID0","ID1")
        if text.count(credit)!=2 or text.count(get)!=2:
            raise ValueError("unexpected L0C hazard pattern")
        text=one(text,"\n      "+credit+"\n","\n      "+credit2+"\n")
        text=one(text,"    "+credit+"\n","    "+credit+"\n    "+credit2+"\n")
        text=one(text,"\n    "+get+"\n","\n    "+get+"\n    "+get2+"\n")
    return text


def split_code(data,mode):
    return f"#define CC_FLOW {CC_MODES.index(mode)}\n".encode()+data


def generate(base, fusion, output, widths, bundle=4, whole=False, overlap=False,
             paired="off", unroll=1, weight_layout="packed", write_mode="plain",wide_output=False,
             cc_mode=None, load_mode=None,issue_mode=None):
    if issue_mode:
        from issue import MODES,tune
        if not (issue_mode in MODES and not cc_mode and not load_mode and widths==[512] and paired=="reuse"
                and bundle==16 and weight_layout=="nz-bulk" and overlap and write_mode=="plain"
                and not wide_output and unroll==1 and not whole):
            raise ValueError("routed store trials need the exact NZ W512 pipeline")
    if load_mode and not (load_mode in LOAD_MODES and not cc_mode and paired=="reuse"
                          and weight_layout=="nz-bulk" and not whole and overlap
                          and write_mode=="plain" and unroll==1):
        raise ValueError("load experiment requires disjoint input banks and piped NZ bulk")
    if cc_mode and not (cc_mode in CC_MODES and paired=="reuse" and weight_layout=="nz-bulk"
                        and write_mode=="plain" and not whole and overlap and unroll==1):
        raise ValueError("split L0C needs paired NZ bulk and piped stores")
    if wide_output and not (widths==[512,1024] and paired=="reuse" and not whole and
                            overlap and weight_layout=="nz-bulk" and write_mode=="plain" and unroll==1):
        raise ValueError("wide output uses two physical NZ 512 planes, piped single writes")
    if write_mode!="plain" and (widths!=[512] or unroll!=1 or not overlap):
        raise ValueError("paired pitch test needs a single 512-column format and piped store")
    split_tail=(widths==[256,512] and paired=="reuse" and weight_layout=="nz-bulk" and
                overlap and bundle==16 and unroll==1 and write_mode=="plain" and not whole and
                not wide_output and not cc_mode and not issue_mode and load_mode in (None,"tileskeep"))
    if weight_layout!="packed" and not wide_output and not split_tail and (widths!=[512] or paired=="off" or whole):
        raise ValueError("native NZ currently requires paired 512-column panels")
    for name, pin in PINS.items():
        path = (fusion if name.endswith(".cce") else base) / name
        if sha(path) != pin:
            raise ValueError(f"wrong dependency {path}")
    ir = packed_input((base / "half.mlir").read_text(), bundle, whole)
    epilogue = (fusion / "route_store.cce").read_text()
    restore = (fusion / "route_fast.cce").read_text()
    if overlap:
        ir,epilogue=pipeline_store(ir,epilogue)
    if paired!="off" and (512 not in widths or whole):
        raise ValueError("paired panels require width 512 with three 128-K inputs")
    epilogue=routed_pitch(routed_unroll(epilogue, unroll),write_mode)
    for width in widths:
        dest = output / f"w{width}"
        dest.mkdir()
        text=specialize(ir,width)
        if split_tail and width==256:
            text=paired_panels(text,True,panels=1)
        if width==512 and paired!="off":
            text=paired_panels(text, paired!="rotate")
            if paired in ("spans","pairs"):
                text=contiguous_panels(text,paired=="pairs")
        wide=wide_output and width==1024
        if wide:
            text=four_panels(text)
        program=native_weight(text, weight_layout)
        if load_mode:
            program=load_schedule(program,load_mode)
        if issue_mode:
            program,epilogue=tune(program,epilogue,issue_mode)
        (dest / "col.mlir").write_text(split_cube(program,cc_mode) if cc_mode else program)
        if weight_layout!="packed":
            dep="nz_load.cce" if load_mode else ("nz_split.cce" if cc_mode else "nz_panel.cce")
            data=Path(__file__).with_name(dep).read_bytes()
            if load_mode:
                data=load_code(data,load_mode)
            (dest/"nz.cce").write_bytes(split_code(data,cc_mode) if cc_mode else data)
        store=wide_store(epilogue) if wide else one(epilogue, "int hidden=2048", f"int hidden={width}")
        (dest / "store.cce").write_text(store)
        (dest / "restore.cce").write_text(vector(restore, 512 if wide else width))


def manifest(folder, settings=None):
    candidates = {}
    for file in sorted(folder.glob("w*/*")):
        if file.suffix in {".o", ".mlir", ".cce", ".bc"}:
            candidates[str(file.relative_to(folder))] = sha(file)
    recipes = {n: sha(Path(__file__).parent / n) for n in ("make_columns.py", "build_columns.sh")}
    if settings and settings.get("issue_mode"):
        recipes["issue.py"]=sha(Path(__file__).with_name("issue.py"))
    if settings and settings.get("weight_layout"):
        cc=settings.get("cc_mode")
        load=settings.get("load_mode")
        dep="nz_load.cce" if load else ("nz_split.cce" if cc else "nz_panel.cce")
        path=Path(__file__).with_name(dep)
        recipes[dep]=sha(path)
        expected=hashlib.sha256(split_code(path.read_bytes(),cc)).hexdigest() if cc else recipes[dep]
        if load:
            if load.startswith("tiles"):
                recipes["nz_tiles.cce"]=sha(path.with_name("nz_tiles.cce"))
            expected=hashlib.sha256(load_code(path.read_bytes(),load)).hexdigest()
        if any(candidates[f"w{w}/nz.cce"]!=expected for w in settings["widths"]):
            raise ValueError("different direct weight producer")
    (folder / "index.json").write_text(json.dumps(
        dict(parents=PINS, files=candidates, generator=recipes, settings=settings), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("fusion", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("width", nargs="+", type=int)
    p.add_argument("--finish", action="store_true")
    p.add_argument("--bundle",type=int,default=4)
    p.add_argument("--full-k",action="store_true")
    p.add_argument("--piped-store",action="store_true")
    p.add_argument("--pair-tile",choices=["off","rotate","reuse","spans","pairs"],default="off")
    p.add_argument("--store-unroll",type=int,choices=[1,2,4,8],default=1)
    p.add_argument("--cc-mode",choices=CC_MODES)
    p.add_argument("--load-mode",choices=LOAD_MODES)
    p.add_argument("--issue-mode",choices=("fence","steady","stagger","compact"))
    p.add_argument("--wide-output",action="store_true",
                   help="add a 1024-wide NZ kernel which writes into adjacent 512-column planes")
    p.add_argument("--write-mode",choices=["plain","two32","one64","two64"],default="plain")
    p.add_argument("--weight-layout",choices=["packed","nz-strided","nz-bulk"],default="packed")
    args = p.parse_args()
    if args.finish:
        manifest(args.output, dict(bundle=args.bundle, whole_k=args.full_k,
                                   piped_store=args.piped_store, widths=args.width,
                                   paired=args.pair_tile, unroll=args.store_unroll,
                                   **({"output_planes":512} if args.wide_output else {}),
                                   **({"cc_mode":args.cc_mode} if args.cc_mode else {}),
                                   **({"issue_mode":args.issue_mode} if args.issue_mode else {}),
                                   **({"load_mode":args.load_mode} if args.load_mode else {}),
                                   **({"write_mode":args.write_mode} if args.write_mode!="plain" else {}),
                                   **({"weight_layout":args.weight_layout} if args.weight_layout!="packed" else {})))
    else:
        generate(args.base, args.fusion, args.output, args.width,args.bundle,args.full_k,args.piped_store,
                 args.pair_tile, args.store_unroll,args.weight_layout,args.write_mode,args.wide_output,args.cc_mode,args.load_mode,args.issue_mode)
